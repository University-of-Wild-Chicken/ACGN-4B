#!/usr/bin/env python3
"""Recount 32-draw fixed-pivot search and its controls by the origin of the held-out input."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_pivot32 import ARMS, COMMIT, INPUTS, ROOT, indexed, load_ledger, payload_hash, read, require, rows


def summarize(bundle):
    schedule = INPUTS / "schedules/heldout.jsonl"
    protocol = read(bundle / "search/protocol.json")
    receipt = read(bundle / "audit/receipt.json")
    audited = receipt["result"]
    compare = read(bundle / "search/comparison.json")
    require(audited["complete"] and protocol["acgn_commit"] == audited["acgn_commit"] == COMMIT
            and not audited["unresolved_uncredited_pairs"], "Expected completed frozen v3.6 audit")
    require(payload_hash(schedule) == protocol["schedule_sha256"], "Schedule identity changed")
    inputs = indexed(rows(schedule), "input_key")
    pivot_file = bundle / "audit/per-pivot.jsonl"
    require(payload_hash(pivot_file) == receipt["audit_files"]["per-pivot.jsonl"], "Pivot ledger changed")
    parents = list(rows(pivot_file))
    require(len(parents) == len({(p["input_key"], p["parent_key"]) for p in parents}) == audited["eligible_pivots"],
            "Incorrect audited pivot count")
    origins = {r["origin"] for r in inputs.values()}
    require(origins == {"alloy4fun", "synthetic"}, "Unexpected origin labels")
    by_origin = {}
    all_parents = {p["input_key"] for p in parents}
    for origin in sorted(origins):
        keys = {k for k, r in inputs.items() if r["origin"] == origin}
        pp = [p for p in parents if p["input_key"] in keys]
        productive = [p for p in pp if p["discoveries"] > 0]
        by_origin[origin] = dict(inputs=len(keys), pivot_inputs=len(keys & all_parents), eligible_pivots=len(pp),
                                 pivot_share=len(pp)/len(parents), productive_pivots=len(productive),
                                 inputs_with_children=len({p["input_key"] for p in productive}),
                                 pivot_mutation_draws=sum(p["draws"] for p in pp),
                                 pivot_children=sum(p["discoveries"] for p in pp),
                                 children_outside_root=sum(p["outside_root"] for p in pp), arms={})

    all_hits = {}
    child_counts = Counter()
    source_hashes = dict(heldout_schedule=protocol["schedule_sha256"], per_pivot=payload_hash(pivot_file))
    for arm in ARMS:
        ledger = bundle / "search" / arm / "draws.jsonl"
        source_hashes[arm] = payload_hash(ledger)
        require(source_hashes[arm] == compare["arms"][arm]["draws_sha256"], f"{arm} ledger changed")
        by_input = load_ledger(ledger, inputs, protocol["budget"])
        hits = set()
        for origin, out in by_origin.items():
            counts = Counter()
            for k, ds in by_input.items():
                if inputs[k]["origin"] != origin:
                    continue
                finds = [d for d in ds if d["discovery"]]
                require(len({d["normalized_candidate"] for d in finds}) == len(finds), "Repeated credit")
                counts.update(draws=len(ds), discoveries=len(finds), hit_inputs=bool(finds))
                if finds:
                    hits.add(k)
                if k in all_parents:
                    post = [d for d in finds if d["ordinal"] > protocol["model_prefix"]]
                    counts["continuation_discoveries_on_pivot_inputs"] += len(post)
                    if arm == "hybrid":
                        require(all(d["stage"] == "pivot" for d in post), "Unexpected source for a continuation")
                        child_counts.update((k, d["parent_key"]) for d in post)
            out["arms"][arm] = dict(**counts, hit_rate=counts["hit_inputs"]/out["inputs"])
        all_hits[arm] = hits
        require(len(hits) == audited["arms"][arm]["inputs_with_discovery"]
                and sum(out["arms"][arm]["discoveries"] for out in by_origin.values()) == audited["arms"][arm]["discoveries"],
                "Origin splits disagree with audited totals")
    require(all_hits["hybrid"] == all_hits["always_root"], "Paired hit sets differ")
    require(child_counts == Counter({(p["input_key"], p["parent_key"]): p["discoveries"] for p in parents
                                     if p["discoveries"]}), "Child-level and per-parent counts differ")
    for out in by_origin.values():
        a, b = out["arms"]["hybrid"], out["arms"]["always_root"]
        out["fixed_minus_paired_original"] = a["discoveries"] - b["discoveries"]
        require(out["fixed_minus_paired_original"] == out["pivot_children"] - b["continuation_discoveries_on_pivot_inputs"],
                "Paired gain differs from change within pivot inputs")
    return dict(acgn_commit=COMMIT, seed=protocol["seed"], draws_per_input=protocol["budget"],
                eligible_pivots=len(parents), by_origin=by_origin, source_sha256=source_hashes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, default=ROOT / "evidence/v3.6/pivot-search-32")
    cli.add_argument("--output", type=Path, help="write the JSON result to this file instead of stdout")
    args = cli.parse_args()
    report = json.dumps(summarize(args.bundle), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")
