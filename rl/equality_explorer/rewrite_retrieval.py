"""Retrieve strictly verified training rewrites using alpha-invariant structural features."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import alpha_key
from .discovery_audit import native_status, validate_accepted
from .open_novelty import classify


def content_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def contextual_key(row):
    return sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        yield from map(json.loads, stream)


def write_rows(path, rows, *, sort_keys=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(row, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False) + "\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


IDENTITY = ("id", "input_key", "context", "source", "group", "origin", "split")
PUBLIC = (*IDENTITY, "example_id", "candidate", "normalized_candidate", "outside_mutation_menu")


def make_entry(train_record, candidate, *, source_norm, candidate_norm, teacher_keys, verification,
               checks, menu_keys, provenance, unresolved_menu=()):
    """Construct a train example from normalized forms and the complete three-scope evidence."""
    row = {k: train_record[k] for k in IDENTITY}
    row.update(candidate=candidate, normalized_source=source_norm["normalized_sha256"],
               normalized_candidate=candidate_norm["normalized_sha256"],
               source_norm=source_norm, candidate_norm=candidate_norm, teacher_keys=sorted(set(teacher_keys)),
               verification=verification, scopes4_5=checks, menu_keys=sorted(set(menu_keys)-{None}),
               provenance=provenance)
    if unresolved_menu:
        row["unresolved_menu"] = sorted(set(unresolved_menu))
    row["outside_mutation_menu"] = not unresolved_menu and row["normalized_candidate"] not in row["menu_keys"]
    row["example_id"] = content_hash(row)
    validate_entry(row)
    return row


def validate_entry(row):
    if row["example_id"] != content_hash({k:v for k,v in row.items() if k != "example_id"}):
        raise ValueError("Training example content hash mismatch")
    if row["split"] != "train" or contextual_key(row) != row["input_key"] or not row["provenance"]:
        raise ValueError("Training source identity or provenance mismatch")
    v = row["verification"]
    validate_accepted(v)
    if not classify(v, 0.)["novelty_eligible"] or not native_status(row["scopes4_5"]):
        raise ValueError("Training rewrite lacks outside-CanDis or wider-scope evidence")
    for label in ("source", "candidate"):
        norm = row[label + "_norm"]
        if (norm["ast_sha256"] != v[label + "_ast_sha256"] or norm.get("unresolved_obligations")
                or norm["normalized_sha256"] != row["normalized_" + label]):
            raise ValueError("Incomplete or inconsistent normalized form")
    key = row["normalized_candidate"]
    if not row["teacher_keys"] or key == row["normalized_source"] or key in row["teacher_keys"]:
        raise ValueError("Input or teacher normalized form cannot enter the training index")
    if (not row.get("unresolved_menu") and key not in row["menu_keys"]) != row["outside_mutation_menu"]:
        raise ValueError("Incorrect mutation-menu membership")


def write_bank(path, entries, *, train_inputs, embargoed_keys=(), embargoed_groups=()):
    """Promote checked pairs for authorized training inputs into a new index generation."""
    keys, groups = set(embargoed_keys), set(embargoed_groups)
    pairs = {}
    for row in entries:
        validate_entry(row)
        key = row["input_key"]
        reference = train_inputs.get(key)
        if (not reference or reference["split"] != "train" or key in keys or row["group"] in groups
                or any(row[k] != reference[k] for k in IDENTITY)):
            raise ValueError("Training entry is outside the allowed source inventory")
        pair = (key, row["normalized_candidate"])
        if pair in pairs:
            raise ValueError("Duplicate normalized training rewrite")
        pairs[pair] = row
    if not pairs:
        raise ValueError("Empty training rewrite index")
    write_rows(path, (pairs[k] for k in sorted(pairs)), sort_keys=True)


def structural_features(row):
    """Token n-grams, parenthesized spans and declaration n-grams, after per-namespace renaming."""
    features = Counter()
    for field, weight in (("source", 3), ("context", 1)):
        tokens = alpha_key(row[field]).split()
        for n in (1, 2, 3):
            for i in range(len(tokens) - n + 1):
                features[(field, *tokens[i:i+n])] += weight
        if field == "source":
            stack = []
            for i, token in enumerate(tokens):
                if token == "(":
                    stack.append(i)
                elif token == ")" and stack:
                    start = stack.pop()
                    if i - start <= 20:
                        features[("span", *tokens[start+1:i])] += 4
    return features


class RewriteIndex:
    """BM25 on training source/context only; distinct groups and alpha-equivalent sources excluded."""

    def __init__(self, entries):
        self.examples = {}
        self.features = {}
        self.source_shapes = {}
        self.frequencies = Counter()
        for row in entries:
            validate_entry(row)
            k, dst = row["input_key"], row["normalized_candidate"]
            variants = self.examples.setdefault(k, {})
            if dst in variants:
                raise ValueError("Duplicate normalized pair in retrieval index")
            variants[dst] = row
            if k not in self.features:
                f = structural_features(row)
                self.features[k] = f
                self.source_shapes[k] = alpha_key(row["source"])
                self.frequencies.update(f.keys())
        if not self.features:
            raise ValueError("Empty training index")
        self.lengths = {k:sum(v.values()) for k,v in self.features.items()}
        self.mean_length = sum(self.lengths.values()) / len(self.lengths)
        self.idf = {term: math.log1p((len(self.features)-df+.5)/(df+.5)) for term,df in self.frequencies.items()}

    @classmethod
    def load(cls, path):
        return cls(read_rows(path))

    def ranked_sources(self, row):
        """Return query-eligible training source keys and their BM25 scores, best first."""
        if row["input_key"] != contextual_key(row):
            raise ValueError("Invalid query identity")
        query = structural_features(row)
        query_shape = alpha_key(row["source"])
        ranked = []
        for key, variants in self.examples.items():
            sample = next(iter(variants.values()))
            if key == row["input_key"] or sample["group"] == row["group"] or self.source_shapes[key] == query_shape:
                continue
            f = self.features[key]
            penalty = 1.2 * (.25 + .75 * self.lengths[key]/self.mean_length)
            score = sum(self.idf[t] * 2.2 * f[t] / (f[t] + penalty) for t in query if t in f)
            if score > 0:
                ranked.append((-score, key))
        return [(key, -score) for score, key in sorted(ranked)]

    def select_sources(self, ranked, limit=2):
        """Select one preferred rewrite per source with distinct groups and predicate shapes."""
        if limit < 0:
            raise ValueError("Invalid retrieval limit")
        selected = []
        groups = set()
        shapes = set()
        for key, score in ranked:
            if len(selected) == limit:
                break
            choices = self.examples[key].values()
            # Prefer a verified out-of-menu example for equally relevant source predicates.
            sample = min(choices, key=lambda r:(not r["outside_mutation_menu"], len(r["candidate"]), r["example_id"]))
            shape = self.source_shapes[key]
            if sample["group"] in groups or shape in shapes:
                continue
            groups.add(sample["group"])
            shapes.add(shape)
            selected.append({**{k:sample[k] for k in PUBLIC}, "retrieval_score":score})
        return selected

    def search(self, row, limit=2):
        return self.select_sources(self.ranked_sources(row), limit)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--schedule", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--limit", type=int, default=2)
    args = p.parse_args()
    index = RewriteIndex.load(args.index)
    write_rows(args.output, (dict(id=r["id"], input_key=r["input_key"], examples=index.search(r, args.limit))
                             for r in read_rows(args.schedule)))


if __name__ == "__main__":
    main()
