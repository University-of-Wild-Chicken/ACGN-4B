"""Retrieve a verified recent rewrite when its changed source fragment occurs in the query."""
import argparse
from collections import Counter
from pathlib import Path
import re

from .data import alpha_key
from .rewrite_retrieval import PUBLIC, RewriteIndex, read_rows, validate_entry, write_rows


# These Alloy tokens express a predicate, relational operation, or quantifier. Grouping and
# binder punctuation alone do not demonstrate a shared operation.
OPERATORS = frozenset("""
    all and or implies iff not no some one lone in disj let else sum
    always eventually after before historically once since until releases triggered
    = < > <= >= =< ! && || => <=> -> ~ * ^ # + - & ++ . <: :> ' << >> >>>
""".split())
NAME = re.compile(r"^[SFV][0-9]+$")
MIN_SCORE_RATIO = 0.70


def operator_windows(source):
    """Count contiguous triples after stripping parentheses and abstracting each slot to its namespace."""
    tokens = [token[0] if NAME.fullmatch(token) else token
              for token in alpha_key(source).split() if token not in ("(", ")")]
    triples = zip(tokens, tokens[1:], tokens[2:])
    return Counter(triple for triple in triples if OPERATORS.intersection(triple))


class RecentRewriteIndex(RewriteIndex):
    def __init__(self, entries, previous_entries):
        prior = {}
        for entry in previous_entries:
            validate_entry(entry)
            pair = (entry["input_key"], entry["normalized_candidate"])
            if pair in prior:
                raise ValueError("Duplicate normalized pair in previous bank")
            prior[pair] = entry["example_id"]
        super().__init__(entries)
        self.new_examples = set()
        self.new_outside = set()
        self.changed = {}
        for key, variants in self.examples.items():
            recent = []
            for normalized, entry in variants.items():
                previous = prior.pop((key, normalized), None)
                if previous is not None:
                    if previous != entry["example_id"]:
                        raise ValueError("Evidence for a previous normalized pair changed")
                    continue
                self.new_examples.add(entry["example_id"])
                if entry["outside_mutation_menu"]:
                    self.new_outside.add(entry["example_id"])
                    changed = operator_windows(entry["source"]) - operator_windows(entry["candidate"])
                    recent.append((entry, changed))
            if recent:
                self.changed[key] = recent
        if prior:
            raise ValueError("Expanded bank lost previously verified pairs")

    @classmethod
    def from_banks(cls, bank, previous):
        return cls(read_rows(bank), read_rows(previous))

    def search_with_trace(self, row):
        ranked = self.ranked_sources(row)
        baseline = self.select_sources(ranked, 2)
        trace = dict(input_key=row["input_key"], id=row["id"],
                     baseline=[ex["example_id"] for ex in baseline], eligible_sources=0,
                     eligible_new_outside=0, passing_score=0, passing_both=0)
        if len(baseline) < 2:
            return baseline, dict(trace, decision="fewer_than_two_eligible_sources")
        first, second = baseline
        trace["reference_score"] = second["retrieval_score"]
        if first["example_id"] in self.new_outside:
            return baseline, dict(trace, decision="new_outside_anchor")
        query_windows = operator_windows(row["source"])
        best = None
        best_entry = None
        for rank, (key, score) in enumerate(ranked, 1):
            if key not in self.changed or self.source_shapes[key] == self.source_shapes[first["input_key"]]:
                continue
            recent = self.changed[key]
            if recent[0][0]["group"] == first["group"]:
                continue
            trace["eligible_sources"] += 1
            trace["eligible_new_outside"] += len(recent)
            if score < MIN_SCORE_RATIO * second["retrieval_score"]:
                continue
            trace["passing_score"] += len(recent)
            for entry, changed in recent:
                shared = changed & query_windows
                matches = sum(shared.values())
                if not matches:
                    continue
                trace["passing_both"] += 1
                coverage = matches / sum(changed.values())
                choice = (-score, -coverage, -matches, len(entry["candidate"]), entry["example_id"])
                if best is None or choice < best:
                    best = choice
                    best_entry = {**{k:entry[k] for k in PUBLIC}, "retrieval_score":score}
                    trace.update(selected_source_rank=rank, score_ratio=score / second["retrieval_score"],
                                 changed_coverage=coverage, matched_windows=sorted(" ".join(w) for w in shared))
        if best_entry is None:
            return baseline, dict(trace, decision="no_qualifying_new_rewrite")
        return [first, best_entry], dict(trace, decision="selected_new_rewrite")

    def search(self, row, limit=2):
        if limit != 2:
            raise ValueError("This policy allocates exactly two retrieval slots")
        return self.search_with_trace(row)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("index", "previous-index", "schedule", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--trace", type=Path)
    args = p.parse_args()
    index = RecentRewriteIndex.from_banks(args.index, args.previous_index)
    outputs, traces = [], []
    for query in read_rows(args.schedule):
        result, trace = index.search_with_trace(query)
        outputs.append(dict(id=query["id"], input_key=query["input_key"], examples=result))
        traces.append(trace)
    write_rows(args.output, outputs)
    if args.trace:
        write_rows(args.trace, traces)


if __name__ == "__main__":
    main()
