#!/usr/bin/env python3
"""Recount frozen-v3.7 residual search outcomes from the slot and witness ledgers."""

import argparse
from collections import Counter
from pathlib import Path

from audit_pivot32 import file_hash, read, require, write
from frontier_discoveries import parent_clusters
from fullmenu_multiseed_statistics import (
    ARMS,
    BOOTSTRAPS,
    SEEDS,
    counts,
    observed,
    paired_hits,
    paired_interval,
    sign_summary,
    stress,
)
from multiseed_verify import HISTORICAL, historical_witnesses
from v37_audit_native import COMMIT, ROOT, STUDY, schedule

PRIOR = ROOT / "evidence/v3.6/full-menu-multiseed/audit/stress.jsonl.gz"
PRIOR_HASH = "a75acaa0f0f7c83cae83b4e14acdacd5e58f28b774ce82248623c720ffce719b"
CLEAN = "after_observed_counterexamples"


def analyze(study, *, shared=None, adapter_sha256=None, training_baseline="v3.6"):
    design = read(study / "design.json")
    require(
        tuple(design["seeds"]) == SEEDS and design["release"]["commit"] == COMMIT,
        "Different release or seeds",
    )
    cohort = read((shared or study) / "handoff.json")
    assigned = {x["input_key"]: x["draws"] for x in cohort["allocation"]}
    human = {x["input_key"] for x in cohort["allocation"] if x["origin"] == "alloy4fun"}
    require(
        len(assigned) == cohort["residual"]
        and len(human) == cohort["human_inputs"]
        and sum(assigned.values()) == 5192,
        "Incomplete residual",
    )
    first = study / f"seed-{SEEDS[0]}" / ARMS[0] / "allocation.json"
    registration = {
        "allocation_sha256": file_hash(first),
        "adapter_sha256": adapter_sha256 or design["adapter_sha256"],
    }
    native = study / "audit/stress.jsonl.gz"
    checked, failed, inconclusive = stress(native)
    disallowed = {(k, n) for k, n, _ in failed}
    unknown = {(k, n) for k, n, _ in inconclusive} - disallowed
    require(file_hash(PRIOR) == PRIOR_HASH, "Changed v3.6 witness ledger")
    matched, historical = historical_witnesses({(k, n) for k, n, _ in checked})
    old_bad = {(k, n) for k, n, _ in stress(PRIOR)[1]} | matched.keys()
    summary = read(study / "audit/summary.json")
    subjects = schedule()
    seen, stages, by_seed, digests = set(), {}, {}, {}
    for seed in SEEDS:
        folder = study / f"seed-{seed}"
        samples = {}
        for arm in ARMS:
            samples[arm], digests[f"{seed}/{arm}"] = observed(
                folder / arm, seed, assigned, registration
            )
        surfaces = {
            (*p, t) for original in samples.values() for p, (t, _) in original.items()
        }
        local_bad = {(k, n) for k, n, _ in surfaces & failed}
        seen.update(surfaces)
        result = {}
        stages[seed] = {}
        for arm, original in samples.items():
            clean = {p: v for p, v in original.items() if p not in disallowed}
            stages[seed][arm] = clean
            r = counts(clean, human)
            r.update(
                raw_pairs=len(original),
                inconclusive_pairs=len(clean.keys() & unknown),
                within_seed_only=counts(
                    {p: v for p, v in original.items() if p not in local_bad}, human
                ),
                also_remove_historical=counts(
                    {p: v for p, v in clean.items() if p not in old_bad}, human
                ),
            )
            audited = summary["arms"][f"{seed}/{arm}"][CLEAN]
            require(
                r["rewrites"] == audited["all"]["discoveries"]
                and r["all_hits"] == audited["all"]["hit_inputs"]
                and r["human_hits"] == audited["alloy4fun"]["hit_inputs"]
                and r["human_rewrites"] == audited["alloy4fun"]["discoveries"],
                "Independent counts disagree",
            )
            result[arm] = r
        result["difference"] = {
            k: result[ARMS[1]][k] - result[ARMS[0]][k]
            for k in (
                "rewrites",
                "human_hits",
                "all_hits",
                "human_rewrites",
                "model_first",
                "mutation_first",
            )
        }
        result["human_paired"] = paired_hits(
            stages[seed][ARMS[0]], stages[seed][ARMS[1]], human
        )
        by_seed[str(seed)] = result
    require(seen == checked, "Wrong exact stress coverage")
    parents = parent_clusters(subjects)
    primary = {}
    for name, keys in (("rewrites", set(assigned)), ("human_hits", human)):
        groups = [
            members for group in parents if (members := [k for k in group if k in keys])
        ]
        require(
            set().union(*groups) == keys and sum(map(len, groups)) == len(keys),
            "Incomplete parent partition",
        )
        tally = Counter()
        for seed in SEEDS:
            for arm, sign in zip(ARMS, (-1, 1), strict=True):
                hits = Counter(k for k, n in stages[seed][arm] if k in keys)
                for k, n in hits.items():
                    tally[k] += sign * (n if name == "rewrites" else 1)
        left, right = ([by_seed[str(s)][arm][name] for s in SEEDS] for arm in ARMS)
        require(
            sum(tally.values()) == sum(right) - sum(left), "Parent count disagreement"
        )
        primary[name] = dict(
            **sign_summary(left, right),
            interval95=paired_interval(groups, tally),
            parent_clusters=len(groups),
        )
    reached = {
        arm: {s: {k for k, n in stages[s][arm]} & human for s in SEEDS} for arm in ARMS
    }
    people = []
    for k in sorted(human):
        info = {arm: [s for s in SEEDS if k in reached[arm][s]] for arm in ARMS}
        if any(info.values()):
            people.append(dict(input_key=k, id=subjects[k]["id"], **info))
    return {
        "seeds": by_seed,
        "fresh_only": primary,
        "population": {
            "residual": len(assigned),
            "human": len(human),
            "generated": len(assigned) - len(human),
        },
        "bootstrap": {
            "resamples": BOOTSTRAPS,
            "seed": 7493,
            "unit": "eligible parent",
            "conditional_on": f"three matched search seeds and two fixed {training_baseline}-trained checkpoints on the v3.7 residual",
        },
        "human_subjects_reached": people,
        "human_subjects_never_reached": len(human) - len(people),
        "sensitivity": {
            "historical_union": "v3.6 witnessed pairs on the same input and normalized candidate; excluded only in also_remove_historical",
            "historical_witness_inputs": historical,
            "historical_v36_multiseed_and_older_matches": len(
                {(k, n) for k, n, _ in checked} & old_bad
            ),
            "surviving_fresh_with_any_historical_witness": len(
                ({(k, n) for k, n, _ in checked} - disallowed) & old_bad
            ),
        },
        "hashes": {
            "draws": digests,
            "stress": file_hash(native),
            "historical_v36_multiseed": PRIOR_HASH,
            "older_witnesses": HISTORICAL,
            "design": file_hash(study / "design.json"),
            "handoff": file_hash((shared or study) / "handoff.json"),
            "audit": file_hash(study / "audit/SHA256SUMS"),
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    report = analyze(args.study)
    target = args.study / "statistics.json"
    if args.write:
        temporary = target.with_suffix(".partial")
        write(temporary, report)
        temporary.replace(target)
    else:
        require(read(target) == report, "Statistical recount differs")
    print(report["fresh_only"])
