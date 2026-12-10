#!/usr/bin/env python3
"""Compare the two frozen releases on their own CPU residuals and on common inputs."""
import argparse
from pathlib import Path
import json

from audit_pivot32 import INPUTS, ROOT, file_hash, read, require, rows
from escape_full_root import publish_json

OLD = ROOT / "evidence/v3.6/full-menu-multiseed"
OLD_CPU = ROOT / "evidence/v3.6/full-menu-406"
NEW = ROOT / "evidence/v3.7/full-menu-multiseed"
ARMS = ("rloo-all", "escape-all")
SEEDS = (7494, 7495, 7496)


def allocated(records, roster):
    result = {}
    for r in records:
        k = r["input_key"]
        row = roster[k]
        require(
            r["id"] == row["id"] and r.get("origin", row["origin"]) == row["origin"],
            "Different held-out input",
        )
        result[k] = (r["draws"], row["origin"])
    require(
        len(result) == len(records) and sum(n for n, _ in result.values()) == 5192,
        "Invalid allocation",
    )
    return result


def tally(pairs, human):
    hits = {k for k, _ in pairs}
    return dict(rewrites=len(pairs), hit_inputs=len(hits), human_hits=len(hits & human))


def compare(study):
    roster = {r["input_key"]: r for r in rows(INPUTS / "schedules/heldout.jsonl")}
    alloc = {
        "v3.6": allocated(read(OLD_CPU / "rloo-all/allocation.json"), roster),
        "v3.7": allocated(read(study / "handoff.json")["allocation"], roster),
    }
    roots = {v: set(a) for v, a in alloc.items()}
    common = roots["v3.6"] & roots["v3.7"]
    human = {k for a in alloc.values() for k, (_, o) in a.items() if o == "alloy4fun"}
    require(
        all(alloc["v3.6"][k][1] == alloc["v3.7"][k][1] for k in common),
        "Changed origin",
    )
    joined_slots = {
        k: 4 * min(alloc["v3.6"][k][0], alloc["v3.7"][k][0]) for k in common
    }
    groups = {
        "common_residual": common,
        "only_v36_residual": roots["v3.6"] - common,
        "only_v37_residual": roots["v3.7"] - common,
    }
    out = {
        g: dict(inputs=len(s), human_inputs=len(s & human)) for g, s in groups.items()
    }
    version_results = {}
    pair_sources = {}
    shared_pairs = {s: {a: {} for a in ARMS} for s in SEEDS}
    prefixes = {}
    for version, directory in (("v3.6", OLD), ("v3.7", study)):
        source = directory / "audit/pairs.jsonl.gz"
        pair_sources[version] = file_hash(source)
        stats = read(directory / "statistics.json")
        discoveries = {s: {a: {} for a in ARMS} for s in SEEDS}
        for r in rows(source):
            k, n = r["input_key"], r["normalized_candidate"]
            require(k in roots[version], "Model ran on a routed-out input")
            if r["pooled_stress"] == "counterexample":
                continue
            for label, trace in r["arms"].items():
                s, a = label.split("/")
                ledger = discoveries[int(s)][a]
                local = trace["residual_slot"]
                require(
                    (k, n) not in ledger and 0 < local <= 4 * alloc[version][k][0],
                    "Invalid credited slot",
                )
                ledger[k, n] = local
        result = {}
        for s in SEEDS:
            result[s] = {}
            for a in ARMS:
                ix = discoveries[s][a]
                base = stats["seeds"][str(s)][a]
                total = tally(ix, human)
                require(
                    (total["rewrites"], total["human_hits"])
                    == (base["rewrites"], base["human_hits"]),
                    "Release total disagrees with native recount",
                )
                common_pairs = {
                    (k, n)
                    for (k, n), i in ix.items()
                    if k in common and i <= joined_slots[k]
                }
                shared_pairs[s][a][version] = common_pairs
                result[s][a] = dict(
                    full=total, common_matched_prefix=tally(common_pairs, human)
                )
                if version == "v3.7":
                    prefixes[f"{s}/{a}"] = {
                        str(t): tally({p for p, i in ix.items() if i <= t}, human)
                        for t in (1, 4, 8, 16, 32)
                    }
        version_results[version] = result
    overlap = {}
    for s in SEEDS:
        overlap[s] = {}
        for a in ARMS:
            left, right = (shared_pairs[s][a][v] for v in ("v3.6", "v3.7"))
            overlap[s][a] = {
                k: tally(p, human)
                for k, p in (
                    ("shared", left & right),
                    ("v36_only", left - right),
                    ("v37_only", right - left),
                )
            }
    return dict(
        cohorts=out,
        common_allocations=dict(
            inputs=len(common),
            slots=sum(joined_slots.values()),
            neural_draws=sum(joined_slots.values()) // 4,
            equal_per_input_draws=sum(
                alloc["v3.6"][k][0] == alloc["v3.7"][k][0] for k in common
            ),
        ),
        source_pair_ledger_sha256=pair_sources,
        seeds=version_results,
        common_matched_pair_overlap=overlap,
        v37_prefixes=prefixes,
        note="The common comparison counts each shared predicate up to the smaller of its two allocated budgets, including matching mutation slots. Histories, batch composition and the release-qualified retrieval bank can differ. Each release uses its own observed cardinality counterexamples.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=NEW)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    result = compare(opts.study)
    if opts.output:
        publish_json(opts.output, result)
    else:
        require(
            read(opts.study / "version-comparison.json")
            == json.loads(json.dumps(result)),
            "Release comparison differs",
        )
