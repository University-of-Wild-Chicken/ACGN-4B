#!/usr/bin/env python3
"""Check that an isolated timing replay reproduces every original symbolic choice and SAT charge."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from replicate import digest, read
from frontier_costs import verify_sources

COST_FIELDS = ("sat_calls", "alloy_commands", "rewarder_sat_calls", "rewarder_alloy_commands")
CONFIG = ("arm", "cohort", "batch_size", "budget", "acgn", "schedule_sha256", "menu_sha256",
          "references_sha256", "verifier_sha256", "normalizer_sha256", "seed")


def comparable(folder):
    protocol = read(folder / "protocol.json")
    summary = read(folder / "summary.json")
    path = folder / "draws.jsonl.gz"
    if not (summary["complete"] and digest(path) == summary["draws_sha256"]
            and digest(folder / "protocol.json") == summary["protocol_sha256"]):
        raise ValueError("Incomplete timing replay")
    return protocol, summary, path


def check(original, replay):
    old, a, left = comparable(original)
    new, b, right = comparable(replay)
    if old["arm"] not in ("symbolic-single", "symbolic-multi") or any(old[k] != new[k] for k in CONFIG):
        raise ValueError("Protocol differs between symbolic timing runs")
    for protocol in (old, new):
        verify_sources(protocol["source_sha256"])
    # The early engine predates a model-only callback. Its measured source is archived.
    engine = "frontier_search.py"
    if any(old["source_sha256"][f] != h for f, h in new["source_sha256"].items() if f != engine):
        raise ValueError("CPU timing replay changed its solver instrumentation")
    totals = Counter()
    # Time-bearing fields can differ, as can native evidence IDs when an infrastructure retry occurs.
    # Require even per-slot actual backend charges, beyond the proposal and verification classifications.
    fields = ("id", "input_key", "ordinal", "seed", "stage", "candidate", "status", "reason", "typed",
              "normalized_candidate", "first_output", "discovery", "possible_discovery", "parent_slot",
              "parent_depth", "parent_key", "eligible_before_draw", "promoted", "outside_root_menu",
              *COST_FIELDS)
    with gzip.open(left, "rt") as l, gzip.open(right, "rt") as r:
        for d, e in zip(map(json.loads, l), map(json.loads, r), strict=True):
            for k in fields:
                if d.get(k) != e.get(k):
                    raise ValueError(f"Different {k} at {d['id']} slot {d['ordinal']} in {old['arm']}")
            totals.update(slots=1, discoveries=int(d["discovery"]), **{k: d[k] for k in COST_FIELDS})
    if totals["slots"] != old["cohort"] * old["budget"] or any(totals[k] != a[k] or totals[k] != b[k]
                                                              for k in COST_FIELDS):
        raise ValueError("Incomplete replay or unmatched native resources")
    return dict(complete=True, arm=old["arm"], equal_per_slot=list(fields), **totals,
                original_engine_sha256=old["source_sha256"][engine],
                replay_engine_sha256=new["source_sha256"][engine],
                overlapping_training=dict(ledger_sha256=a["draws_sha256"], wall_s=a["actual_elapsed_wall_s"],
                                          inclusive_wall_s=a["inclusive_elapsed_wall_s"]),
                isolated_evaluation=dict(ledger_sha256=b["draws_sha256"], wall_s=b["actual_elapsed_wall_s"],
                                         inclusive_wall_s=b["inclusive_elapsed_wall_s"]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("replay", type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = check(args.original, args.replay)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
