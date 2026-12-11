#!/usr/bin/env python3
"""Count surviving rewrites and human reach at the published continuation-slot budgets."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from audit_pivot32 import ROOT, file_hash, read, require

STUDY = ROOT / "evidence/v3.6/full-menu-multiseed"
BUDGETS = (1, 4, 8, 16, 32, 52)
ARMS = ("rloo-all", "escape-all")


def prefix_table(study):
    stats = read(study / "statistics.json")
    design = study / "design.json"
    if design.is_file():
        seeds = read(design)["seeds"]
    else:
        seeds = read(study / "protocol.json")["independent_search_seeds"]
    stages = {f"{seed}/{a}": defaultdict(list) for seed in seeds for a in ARMS}
    source = study / "audit/pairs.jsonl.gz"
    with gzip.open(source, "rt") as stream:
        for r in map(json.loads, stream):
            if r["pooled_stress"] == "counterexample":
                continue
            for label, trace in r["arms"].items():
                stages[label][trace["residual_slot"]].append(
                    (r["input_key"], r["origin"])
                )
    results = {}
    means = {a: {} for a in ARMS}
    for label, slots in stages.items():
        seed, arm = label.split("/")
        results[label] = {}
        for cap in BUDGETS:
            reached = [p for slot, pairs in slots.items() if slot <= cap for p in pairs]
            counts = dict(
                rewrites=len(reached),
                inputs=len({k for k, _ in reached}),
                human_inputs=len({k for k, origin in reached if origin == "alloy4fun"}),
            )
            results[label][str(cap)] = counts
        last = results[label][str(BUDGETS[-1])]
        ref = stats["seeds"][seed][arm]
        require(
            (last["rewrites"], last["inputs"], last["human_inputs"])
            == (ref["rewrites"], ref["all_hits"], ref["human_hits"]),
            "Final prefix disagrees with independent paired recount",
        )
    for arm in ARMS:
        for cap in BUDGETS:
            counts = [results[f"{seed}/{arm}"][str(cap)] for seed in seeds]
            means[arm][str(cap)] = {
                k: sum(d[k] for d in counts) / len(seeds) for k in counts[0]
            }
    return dict(
        unit="Continuation slots per input including neural, symbolic and exhausted symbolic slots. At 52 every input has finished its assigned 48 or 52 slots. The means give each complete fresh search seed equal weight.",
        pairs_sha256=file_hash(source),
        counts=results,
        means=means,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    args = cli.parse_args()
    print(json.dumps(prefix_table(args.study), indent=2, sort_keys=True))
