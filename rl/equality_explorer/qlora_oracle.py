"""Masked Alloy training rewards and matched held-out evaluation for causal LMs."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import random
from types import SimpleNamespace

from . import transfer_check
from .verifier_build import verify_build
from .data import alpha_key
from .discovery_audit import native_status, validate_accepted
from .open_novelty import DATA_SHA, INFRA, checked_hash, classify, line, write_json
from .policy import Prompt, menu_options
from .proposals import proposal_candidates
from .rewrite_normalizer import RewriteNormalizer
from .train import balanced_order, file_hash, load_records, stable_seed
from .train_mined import rows, selected_prompts
from .verifier import Verifier

SOURCE_FIELDS = ("id", "group", "origin", "context", "source")


def input_key(row):
    return sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()


def public_row(record):
    return {**{key: record.row[key] for key in SOURCE_FIELDS}, "input_key": record.input_key}


def subset(ordered, limit):
    if not 1 <= limit <= len(ordered):
        raise ValueError(f"Requested {limit} of {len(ordered)} eligible inputs")
    return ordered[:limit]


def sft_rows(data, limit, seed=7493):
    """Return only train-split teacher pairs; a source appears once per epoch."""
    checked_hash(Path(data), DATA_SHA)
    unique = {}
    for row in rows(Path(data)):
        if row["split"] == "train":
            key = input_key(row)
            unique.setdefault(key, SimpleNamespace(input_key=key, row=row))
    ordered = balanced_order(unique.values(), random.Random(stable_seed(seed, "qlora", "sft")))
    return [{**public_row(r), "target": r.row["target"]} for r in subset(ordered, limit)]


def training_records(cohort, limit, seed=7493):
    records, _, _ = selected_prompts(Path(cohort))
    ordered = balanced_order(records, random.Random(stable_seed(seed, "train-mined", "inputs")))
    return [public_row(r) for r in subset(ordered, limit)]


def heldout_records(data, limit, seed=7493):
    checked_hash(Path(data), DATA_SHA)
    _, records, _ = load_records(Path(data), 512)
    ordered = balanced_order(records, random.Random(stable_seed(seed, "heldout")))
    return [public_row(r) for r in subset(ordered, limit)]


def verify_candidate(verifier, row, candidate, semantic_classes=None):
    if not isinstance(candidate, str):
        raise TypeError("The sampled candidate must be raw Alloy text")
    # Import here because score_exclusion shares data and build checks with this module.
    from .score_exclusion import checked_native
    verdict = checked_native(verifier, row, candidate, semantic_classes)
    if verdict["status"] in INFRA:
        raise RuntimeError(f"Verifier infrastructure failure on {row['id']}: {verdict}")
    if verdict["accepted"]:
        if verdict.get("canonical_status") == "CANONICAL_ERROR":
            # The independent semantic probe can award correctness. Its absent
            # CanDis classification always excludes the candidate from novelty.
            if classify(verdict, 0.)["novelty_eligible"]:
                raise ValueError("Undetermined CanDis membership received novelty credit")
        else:
            validate_accepted(verdict)
    return verdict


class TrainingOracle(ExitStack):
    def __init__(self, cohort, classes, release, normalizer=None, semantic_classes=None):
        super().__init__()
        cohort = Path(cohort)
        from .conservative_normalization import ConservativeRewarder
        normalizer = Path(normalizer) if normalizer else cohort / "normalizer"
        verify_build(classes, normalizer, release)
        self.semantic_classes = semantic_classes
        records, _, _ = selected_prompts(cohort)
        self.records = {r.input_key: r for r in records}
        self.norm = self.enter_context(RewriteNormalizer(normalizer, release))
        self.verifier = self.enter_context(Verifier(classes, release))
        self.rewarder = ConservativeRewarder(cohort, self.records.keys(), self.norm, 1., 1., adaptive_repeats=True)

    def score_group(self, row, candidates):
        record = self.records[row["input_key"]]
        if public_row(record) != {k: row[k] for k in (*SOURCE_FIELDS, "input_key")}:
            raise ValueError("Training input differs from its sealed source")
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise ValueError("An empty group cannot supply a training reward")
        scores = []
        for candidate in candidates:
            verdict = verify_candidate(self.verifier, row, candidate, self.semantic_classes)
            score = self.rewarder.score(record, candidate, verdict, 2.)
            scores.append(dict(candidate=candidate, verification=verdict, training_reward=score, reward=score["reward"]))
        return scores, self.rewarder.finish_group()


def uniform_group(row, seed=7493):
    prompt = Prompt.read(row["context"], row["source"])
    capacity = SimpleNamespace(config=SimpleNamespace(positions=512))
    options, edits = menu_options(capacity, prompt, proposal_candidates(row["source"]))
    eligible = [option for option, edit in zip(options, edits) if len(edit.replacement) - 1 <= 32]
    rng = random.Random(stable_seed(seed, "evaluation", row["id"], "uniform_menu"))
    return rng.choices(eligible, k=8) if eligible else [row["source"]] * 8


def evaluate_heldout(data, classes, release, normalizer, records, candidate_groups, output, arm, seed=7493, semantic_classes=None):
    """Score exactly eight raw proposals per input with fresh per-arm history."""
    output = Path(output)
    data = Path(data)
    records = list(records)
    if records != heldout_records(data, len(records), seed):
        raise ValueError("Evaluation inputs do not match the frozen held-out order")
    build = verify_build(classes, normalizer, release)["build"]
    teachers = defaultdict(set)
    for row in rows(data):
        if row["split"] == "test":
            teachers[input_key(row)].add(row["target"])
    output.mkdir(parents=True, exist_ok=False)
    transfer_classes = output / "transfer-classes"
    transfer_classes.mkdir()
    transfer = transfer_check.Worker(transfer_check.build(transfer_classes, release), timeout=30)
    totals = Counter(draws=0, typed=0, typed_repeats=0, syntax_positive=0, accepted=0, discoveries=0)
    discovered_inputs = set()
    unresolved_pairs = set()
    origins = Counter()
    with ExitStack() as stack:
        norm = stack.enter_context(RewriteNormalizer(normalizer, release))
        verifier = stack.enter_context(Verifier(classes, release))
        stack.callback(transfer.close)
        ledger = stack.enter_context((output / "draws.jsonl").open("x"))
        evidence = stack.enter_context((output / "discoveries.jsonl").open("x"))
        for row, group in zip_longest(records, candidate_groups):
            if row is None or not isinstance(group, (list, tuple)) or len(group) != 8:
                raise ValueError("Expected exactly eight proposals for every held-out input")
            inp, context = row["input_key"], row["context"]
            origins[row["origin"]] += 1
            normalized_src = norm.normalize(context, row["source"])
            normalized_teachers = [norm.normalize(context, t) for t in teachers[inp]]
            if normalized_src.get("unresolved_obligations") or any(t.get("unresolved_obligations") for t in normalized_teachers):
                raise ValueError(f"Unresolved source or teacher reference for {inp}")
            known = {t["normalized_sha256"] for t in normalized_teachers}
            if not known:
                raise ValueError(f"Missing held-out teacher reference for {inp}")
            seen, retained, cache, transfer_cache = set(), set(), {}, {}
            for ordinal, candidate in enumerate(group, 1):
                if candidate not in cache:
                    cache[candidate] = verify_candidate(verifier, row, candidate, semantic_classes)
                v = cache[candidate]
                dst, repeat, checks, discovery = None, False, None, False
                unresolved = []
                if v["typed"]:
                    n = norm.normalize(context, candidate)
                    if n["ast_sha256"] != v["candidate_ast_sha256"] or normalized_src["ast_sha256"] != v["source_ast_sha256"]:
                        raise ValueError("Verifier and normalizer disagree about source or candidate")
                    dst = n["normalized_sha256"]
                    unresolved = n.get("unresolved_obligations", [])
                    repeat = dst in seen
                    seen.add(dst)
                if classify(v, 0.)["novelty_eligible"] and dst != normalized_src["normalized_sha256"] and dst not in known:
                    if candidate not in transfer_cache:
                        transfer_cache[candidate] = transfer.check({**row, "candidate": candidate})["checks"]
                    checks = transfer_cache[candidate]
                    if any(c["status"] in {"ERROR", "TIMEOUT"} for c in checks):
                        raise RuntimeError(f"Transfer verification failed on {row['id']}: {checks}")
                    if native_status(checks) and dst not in retained and unresolved:
                        unresolved_pairs.add((inp, dst))
                    elif native_status(checks) and dst not in retained:
                        unresolved_pairs.discard((inp, dst))
                        retained.add(dst)
                        discovered_inputs.add(inp)
                        discovery = True
                        line(evidence, dict(**row, candidate=candidate, normalized_candidate=dst,
                             normalized_source=normalized_src["normalized_sha256"], excluded_teacher_keys=sorted(known),
                             scope3=v, scopes4_5=checks, first_draw=ordinal))
                totals.update(draws=1, typed=int(v["typed"]), typed_repeats=int(repeat),
                              syntax_positive=int(v["syntax_reward"] > 0), accepted=int(v["accepted"]),
                              discoveries=int(discovery))
                draw = dict(input_key=inp, id=row["id"], ordinal=ordinal, candidate=candidate, verification=v,
                            normalized_candidate=dst, typed_repeat=repeat, discovery=discovery, scopes4_5=checks)
                if unresolved:
                    draw["unresolved_normalization"] = unresolved
                line(ledger, draw)
    count = len(records)
    report = dict(complete=True, arm=arm, seed=seed, inputs=count, attempts_per_input=8,
                  acgn_commit=build["acgn"]["commit"], verifier_build_sha256=file_hash(Path(classes).parent / "build.json"),
                  cohort_sha256=sha256("\n".join(r["input_key"] for r in records).encode()).hexdigest(),
                  data_sha256=DATA_SHA, normalizer_sha256=file_hash(Path(normalizer) / "build.json"), input_origins=dict(origins),
                  typed_repeat_rate=totals["typed_repeats"]/totals["typed"] if totals["typed"] else None,
                  discovery_inputs=len(discovered_inputs), **totals,
                  draws_sha256=file_hash(output/"draws.jsonl"), discoveries_sha256=file_hash(output/"discoveries.jsonl"))
    if unresolved_pairs:
        report["verified_pairs_with_unresolved_normalization"] = sorted(unresolved_pairs)
    write_json(output/"summary.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "classes", "release", "normalizer", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--semantic-classes", type=Path)
    cli.add_argument("--limit", type=int, default=64)
    cli.add_argument("--seed", type=int, default=7493)
    cli.add_argument("--arm", choices=("uniform", "sft", "rlvr", "base"), required=True)
    cli.add_argument("--candidates", type=Path)
    a = cli.parse_args()
    records = heldout_records(a.data, a.limit, a.seed)
    if a.limit < 1:
        cli.error("--limit must be positive")
    if a.arm == "uniform":
        if a.candidates:
            cli.error("Uniform proposals are generated from the original source menu")
        groups = (uniform_group(record, a.seed) for record in records)
    else:
        if not a.candidates:
            cli.error("The generated arm requires --candidates")
        def generated_groups():
            for r, generated in zip_longest(records, rows(a.candidates)):
                if not r or not generated or (r["id"], r["input_key"]) != (generated["id"], generated["input_key"]):
                    raise ValueError("Generated candidates have a different input order")
                yield generated["candidates"]
        groups = generated_groups()
    result = evaluate_heldout(a.data, a.classes, a.release, a.normalizer, records, groups, a.output, a.arm, a.seed, a.semantic_classes)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
