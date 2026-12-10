#!/usr/bin/env python3
"""Independently verify the fresh v3.7 CPU discoveries and compare routing across tags."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_pivot32 import file_hash, indexed, read, require, rows
from escape_full_root import publish_json
from fullmenu406_verify import check_proof
from v37_audit_native import PIPELINE, check_native, check_or_write
from v37_cpu import COMMIT, ROOT, STUDY, load_handoff, schedule

OLD = ROOT / "evidence/v3.6/full-menu-406/cpu-audit/pairs.jsonl.gz"
OLD_SHA = "8bec0d9e02233d098478205b6fac275729e2a1dd1a09bb2a635bb253332f044a"
FILES = ("bounded.jsonl.gz", "stress.jsonl.gz", "summary.json")
IDENTITY = (
    "source_ast_sha256",
    "candidate_ast_sha256",
    "source_canonical",
    "candidate_canonical",
)


def submitted(root):
    claims, identities = {}, {}

    def add(r, stage, status):
        k, text = r["input_key"], r["candidate"]
        original = r["verification"] if stage == "multi_hop" else r["scope3"]
        ordinal = r.get("ordinal")
        require(
            (k, text) not in claims and original.get("typed") is True,
            "Duplicated or untyped CPU submission",
        )
        claims[k, text] = {
            "key": r["normalized_candidate"],
            "claims": {stage: [{"status": status, "slot": ordinal}]},
        }
        identities[k, text] = {f: original.get(f) for f in IDENTITY}

    for r in rows(root / "cpu-screen/draws.jsonl.gz"):
        if r["discovery"] or r["possible_discovery"]:
            add(r, "multi_hop", "verified" if r["discovery"] else "borderline")
    positives = set()
    for r in rows(root / "full-root/native.jsonl.gz"):
        if r["decision"] in ("verified", "unresolved"):
            add(
                r,
                "full_root",
                "verified" if r["decision"] == "verified" else "borderline",
            )
        if r["decision"] == "verified":
            positives.add((r["input_key"], r["normalized_candidate"], r["candidate"]))
    require(
        positives
        == {
            (r["input_key"], r["normalized_candidate"], t)
            for r in rows(root / "full-root/verified.jsonl.gz")
            for t in r["verified_spellings"]
        },
        "Full-menu positive spellings differ from the raw native stream",
    )
    return claims, identities


def coverage(pairs, inputs):
    result = {}
    for source in ("all", "alloy4fun", "synthetic"):
        group = [
            (k, n) for k, n in pairs if source == "all" or inputs[k]["origin"] == source
        ]
        result[source] = {
            "discoveries": len(group),
            "hit_inputs": len({k for k, _ in group}),
        }
    return result


def compare_routing(pairs, inputs, residual):
    require(file_hash(OLD) == OLD_SHA, "Historical CPU comparison changed")
    previous = list(rows(OLD))
    old_pairs = {(r["input_key"], r["normalized_candidate"]) for r in previous}
    require(
        all(not r["checks"] for r in previous),
        "Historical baseline had cardinality stress cases",
    )
    old_residual = set(inputs) - {k for k, _ in old_pairs}
    common = old_pairs & pairs
    result = {
        label: coverage(group, inputs)
        for label, group in (
            ("both_tags", common),
            ("v36_only", old_pairs - common),
            ("v37_only", pairs - common),
        )
    }
    result["residual"] = {
        label: dict(total=len(group), **Counter(inputs[k]["origin"] for k in group))
        for label, group in (
            ("both_tags", old_residual & residual),
            ("v36_only", old_residual - residual),
            ("v37_only", residual - old_residual),
        )
    }
    return result


def run(root, output, native):
    screen = load_handoff(root)
    refs = screen.references
    inputs = indexed(schedule(), "input_key")
    surfaces, identities = submitted(root)
    if native:
        output.mkdir(parents=True, exist_ok=True)
        check_native(output, inputs, refs, surfaces)
    else:
        check_or_write(output, FILES, False)
    checked, borderline = check_proof(output, inputs, refs, surfaces)
    for r in rows(output / "bounded.jsonl.gz"):
        native_result = r["scope3"]
        require(
            native_result.get("pipeline") == PIPELINE
            or native_result.get("canonical_status") == "CANONICAL_ERROR",
            "Wrong native canonical pipeline",
        )
        require(
            identities[r["input_key"], r["candidate"]]
            == {f: native_result.get(f) for f in IDENTITY},
            "Independent canonical or AST digest differs from the search",
        )

    outcomes = defaultdict(set)
    queries = Counter()
    for spell, item in checked.items():
        outcomes[spell[0], surfaces[spell]["key"]].add(item["outcome"])
        queries.update(item["checks"])
    pairs = set(outcomes)
    residual = {r["input_key"] for r in screen.residual}
    require(
        residual == set(inputs) - {k for k, _ in pairs},
        "CPU route differs from registered positive inputs",
    )
    surviving = {p for p in pairs if "counterexample" not in outcomes[p]}
    conclusive = {p for p in surviving if "inconclusive" not in outcomes[p]}
    result = {
        "acgn_commit": COMMIT,
        "handoff_sha256": file_hash(root / "handoff.json"),
        "bounded_sha256": file_hash(output / "bounded.jsonl.gz"),
        "stress_sha256": file_hash(output / "stress.jsonl.gz"),
        "historical_cpu_pairs_sha256": OLD_SHA,
        "credited_spellings": len(checked),
        "borderline": borderline,
        "registered": coverage(pairs, inputs),
        "after_observed_counterexamples": coverage(surviving, inputs),
        "after_excluding_inconclusive": coverage(conclusive, inputs),
        "cardinality_pairs": sum(
            bool(state - {"outside_selection"}) for state in outcomes.values()
        ),
        "refuted_pairs": len(pairs - surviving),
        "inconclusive_only_pairs": len(surviving - conclusive),
        "queries": queries,
        "comparison_with_v36": compare_routing(surviving, inputs, residual),
    }
    if native:
        publish_json(output / "summary.json", result)
        check_or_write(output, FILES, True)
    else:
        require(
            read(output / "summary.json") == result,
            "CPU independent audit differs from archive",
        )
    print(result["after_observed_counterexamples"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=STUDY)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    run(args.root, args.output or args.root / "cpu-audit", args.native)
