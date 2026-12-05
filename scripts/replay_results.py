#!/usr/bin/env python3
"""Recompute historical results from frozen per-draw verification records using only Python."""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "evidence" / "historical"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(name):
    with gzip.open(DATA / (name + ".gz"), "rt", encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


def check_files(files):
    for name, receipt in files.items():
        digest = hashlib.sha256()
        size = 0
        with gzip.open(DATA / (name + ".gz"), "rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
        require(digest.hexdigest() == receipt["sha256"] and size == receipt["bytes"],
                f"Historical ledger integrity failure: {name}")


def equivalent(v, scope):
    return (v.get("solver") == "sat4j" and v.get("scope") == scope and
            v.get("bitwidth") == (3 if scope == 3 else 4) and v.get("maxseq") == scope and
            v.get("status") == "BOUNDED_EQUIVALENT" and v.get("counterexample") is False and
            v.get("positive_sat") is True and v.get("negative_sat") is True)


def discovery_evidence(row, ref, previous):
    v = row.get("verification") or {}
    k = row["normalized_candidate"]
    if (not k or k in previous or k == ref["source"] or k in ref["teachers"] or
        v.get("typed") is not True or v.get("accepted") is not True or
        v.get("rewarder_score") != 1 or v.get("correctness_reward") != 1 or
        v.get("canonical_equal") is not False or v.get("command_rules") != [] or
        not v.get("candidate_canonical") or not v.get("source_canonical") or
        v["candidate_canonical"] == v["source_canonical"] or not equivalent(v, 3)):
        return False
    extra = row.get("scopes4_5") or []
    return (len(extra) == 2 and equivalent(extra[0], 4) and equivalent(extra[1], 5))


def trajectory_rows(arm, empty):
    replacement = arm.get("empty_menu_ledger")
    for row in rows(arm["ledger"]):
        if not replacement or row["input_key"] not in empty:
            yield row
    if replacement:
        for row in rows(replacement):
            require(row["input_key"] in empty, "Fallback trajectory used for a nonempty menu")
            yield row


def measure(label, arm, schedule, refs, menu):
    cohort = dict(list(schedule.items())[:arm.get("inputs_limit", len(schedule))])
    empty = {key for key in cohort if not menu[key]}
    seen = defaultdict(set)
    found = defaultdict(set)
    ordinals = defaultdict(set)
    counts = dict(inputs=len(cohort), draws=0, typed=0, typed_repeats=0, discoveries=0,
                  discovery_inputs=0, outside_menu=0)
    for row in trajectory_rows(arm, empty):
        key = row["input_key"]
        slot = row.get("allocated_slot", row["ordinal"])
        where = f"{label} {key} slot {slot}"
        require(key in cohort and row["id"] == cohort[key], f"Schedule mismatch: {where}")
        require(0 < slot <= arm["budget"] and slot not in ordinals[key], f"Invalid slot: {where}")
        if ordinals[key]:
            require(slot > max(ordinals[key]), f"Unordered draws: {where}")
        ordinals[key].add(slot)
        counts["draws"] += 1
        typed = row.get("typed", (row.get("verification") or {}).get("typed")) is True
        normalized = row["normalized_candidate"]
        if typed:
            require(normalized, f"Typed draw lacks a comparison key: {where}")
            counts["typed"] += 1
            counts["typed_repeats"] += int(normalized in seen[key])
            seen[key].add(normalized)
        qualifies = discovery_evidence(row, refs[key], found[key])
        require(qualifies == row["discovery"], f"Qualification disagrees with verdict: {where}")
        if qualifies:
            found[key].add(normalized)
            counts["discoveries"] += 1
            counts["outside_menu"] += int(normalized not in menu[key])
    counts["discovery_inputs"] = sum(bool(v) for v in found.values())
    if arm["budget"] == 8 or arm.get("full_budget"):
        require(all(len(ordinals[k]) == arm["budget"] for k in cohort), f"Incomplete slots: {label}")
    for field, expected in arm["expected"].items():
        require(counts[field] == expected, f"{label} {field}: computed {counts[field]}, expected {expected}")
    counts["typed_rate"] = counts["typed"] / counts["draws"]
    counts["typed_repeat_rate"] = counts["typed_repeats"] / counts["typed"]
    return counts


def transfer_training():
    targets = set()
    example_ids = set()
    trial_ids = set()
    counters = Counter()
    for row in rows("transfer-labels.jsonl"):
        example = row["example_id"]
        require(example not in example_ids, f"Repeated example {example}")
        example_ids.add(example)
        observations = row["trials"]
        require(len({t["input_key"] for t in observations}) == len(observations) == 4,
                f"Missing distinct targets for {example}")
        total = 0
        for trial in observations:
            require(trial["trial_id"] not in trial_ids, "Repeated trial")
            trial_ids.add(trial["trial_id"])
            targets.add(trial["input_key"])
            credits = len(set(trial["verified_children"]))
            require(credits == trial["distinct_verified"] == len(trial["verified_children"]),
                    "Duplicate or missing child credit")
            require(trial["usable_pivots"] > 0 or credits == 0, "Child credit without a usable pivot")
            counters["without_pivot"] += int(trial["usable_pivots"] == 0)
            counters["positive_trials"] += int(credits > 0)
            total += credits
        require(total == row["distinct_verified"], "Example score differs from its four trials")
        counters["zero_examples"] += int(total == 0)
        counters["verified_child_credits"] += total
    counters.update(examples=len(example_ids), targets=len(targets), trials=len(trial_ids))
    require(counters == {"examples": 887, "targets": 237, "trials": 3548, "without_pivot": 3083,
                         "positive_trials": 435, "zero_examples": 527, "verified_child_credits": 1007},
            f"Transfer-label replay mismatch: {counters}")
    return dict(counters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable results")
    parser.add_argument("--arm", action="append", help="replay only the named arm (repeatable)")
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    arms = manifest["arms"]
    if args.arm:
        unknown = set(args.arm) - arms.keys()
        if unknown:
            parser.error("unknown arms: " + ", ".join(sorted(unknown)) + "; choose from " + ", ".join(arms))
        arms = {name: arms[name] for name in args.arm}
    needed = {"inputs.jsonl", "references.json", "menus.jsonl", "transfer-labels.jsonl"}
    for arm in arms.values():
        needed.add(arm["ledger"])
        if "empty_menu_ledger" in arm:
            needed.add(arm["empty_menu_ledger"])
    check_files({k: manifest["files"][k] for k in sorted(needed)})
    with gzip.open(DATA / "references.json.gz", "rt", encoding="utf8") as f:
        refs = json.load(f)
    schedule = {r["input_key"]: r["id"] for r in rows("inputs.jsonl")}
    menus = {m["input_key"]: {m["keys"][candidate] for candidate in m["uniform32"]}
             for m in rows("menus.jsonl")}
    require(len(schedule) == 649 and refs.keys() == menus.keys() == schedule.keys(), "Cohort mismatch")
    results = {k: measure(k, arm, schedule, refs, menus) for k, arm in arms.items()}
    labels = transfer_training()
    if args.json:
        print(json.dumps(dict(historical_release_commit=manifest["release_commit"],
                              arms=results, transfer_training=labels), indent=2))
    else:
        print("Archived ACGN " + manifest["release_commit"])
        print(f"{'Arm':<40}{'Draws':>7}{'Typed':>7}{'Repeats':>8}{'Repeat %':>10}{'Distinct':>10}{'Hits':>6}")
        for name, r in results.items():
            print(f"{name:<40}{r['draws']:>7}{r['typed']:>7}{r['typed_repeats']:>8}"
                  f"{100*r['typed_repeat_rate']:>10.2f}{r['discoveries']:>10}{r['discovery_inputs']:>6}")
        print(f"Transfer labels: {labels['verified_child_credits']} child credits in {labels['trials']} trials.")


if __name__ == "__main__":
    main()
