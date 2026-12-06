#!/usr/bin/env python3
"""Test cardinality-bearing residual discoveries under larger Alloy scopes and integer widths."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import tempfile

from audit_pivot32 import INPUTS, ROOT, decision, file_hash, indexed, read, require, rows
from escape_baseline import load_draws
from escape_families.cohort import emit_gzip, java_worker
from escape_families.stress import CARDINALITY_TESTS, stress_pair
from escape_resource_curves import ARMS


def analyze(directory, proof, probes, native, comparison_path, full_root_ledger):
    schedule = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    references = ROOT / "evidence/v3.6/pivot-search-32/audit"
    refs = read(references / "references.json")
    require(
        file_hash(references / "references.json")
        == read(references / "receipt.json")["audit_files"]["references.json"],
        "Unsealed search exclusions",
    )
    comparison = read(comparison_path)
    require(
        file_hash(full_root_ledger) == comparison["full_root_sensitivity"]["verified_sha256"],
        "Unrestricted symbolic control differs from the search comparison",
    )
    root_hits = {row["input_key"] for row in rows(full_root_ledger)}
    require(
        comparison["proof"]["proof_sha256"] == file_hash(proof),
        "Discovery proof differs from comparison",
    )
    confirmed = {}
    for p in rows(proof):
        s = p["input_key"], p["candidate"]
        require(s not in confirmed, "Repeated discovery-proof surface")
        confirmed[s] = p
    evidence, totals = defaultdict(set), {}
    for arm in ARMS:
        summary, draws = load_draws(directory / arm)
        count = 0
        for d in draws:
            if d["discovery"]:
                s = d["input_key"], d["candidate"]
                require(
                    confirmed[s]["normalized_candidate"] == d["normalized_candidate"]
                    and decision(confirmed[s], refs[s[0]]) == "verified",
                    "Surface is absent from the independently verified bounded discoveries",
                )
                evidence[s].add(arm)
                count += 1
        require(count == summary["discoveries"], "Incomplete search ledger")
        totals[arm] = count
    # In masked Alloy, every cardinality operator has the terminal '#'. Verify its parsed
    # CARDINALITY node and both AST hashes on every selected pair before solver submission.
    selected = {s for s in evidence if "#" in s[1] or "#" in schedule[s[0]]["source"]}
    if native:
        with tempfile.TemporaryDirectory() as temp, java_worker(Path(temp)) as request:

            def run():
                for key, target in sorted(selected):
                    row = schedule[key]
                    canon = confirmed[key, target]
                    identity = key + "/" + canon["normalized_candidate"]
                    common = dict(
                        id=identity, context=row["context"], source=row["source"], candidate=target
                    )
                    parsed = request(**common)
                    for side in ("source", "candidate"):
                        require(
                            parsed[side]["sha256"] == canon["scope3"][side + "_ast_sha256"],
                            "Different parsed term",
                        )
                    results = stress_pair(
                        request,
                        pair_id=identity,
                        context=row["context"],
                        source=row["source"],
                        candidate=target,
                        source_tree=parsed["source"]["tree"],
                        candidate_tree=parsed["candidate"]["tree"],
                        include_closure=False,
                    )
                    require(
                        len(results) == len(CARDINALITY_TESTS),
                        "Cardinality token did not parse as a cardinality test",
                    )
                    yield dict(
                        input_key=key,
                        normalized_candidate=canon["normalized_candidate"],
                        candidate=target,
                        checks=results,
                    )

            part = probes.with_suffix(".partial")
            emit_gzip(part, run())
            part.replace(probes)
    seen = set()
    refuted = set()
    counts = {a: Counter() for a in ARMS}
    details = {a: defaultdict(Counter) for a in ARMS}
    for row in rows(probes):
        s = row["input_key"], row["candidate"]
        require(
            s in selected
            and s not in seen
            and confirmed[s]["normalized_candidate"] == row["normalized_candidate"],
            "Unregistered cardinality stress result",
        )
        seen.add(s)
        require(
            [(c["scope"], c["bitwidth"]) for c in row["checks"]] == list(CARDINALITY_TESTS),
            "Missing or reordered stress query",
        )
        outcomes = []
        for c in row["checks"]:
            if "mismatch" in c:
                outcome = "counterexample" if c["mismatch"] else "no_counterexample"
                if c["mismatch"]:
                    require(
                        c["source"] != c["candidate"] and c.get("assignments"),
                        "Missing SAT witness",
                    )
            else:
                outcome = c["status"]
                require(outcome in ("timeout", "worker_failure"), "Unknown solver outcome")
            outcomes.append(outcome)
            for arm in evidence[s]:
                details[arm][f'{c["scope"]}/{c["bitwidth"]}'][outcome] += 1
        for arm in evidence[s]:
            counts[arm]["tested"] += 1
            counts[arm]["refuted"] += int("counterexample" in outcomes)
            counts[arm]["inconclusive"] += int(
                "counterexample" not in outcomes
                and any(o in ("timeout", "worker_failure") for o in outcomes)
            )
        if "counterexample" in outcomes:
            refuted.add(s)
    require(seen == selected, "Some selected surfaces were omitted")

    def retained_counts(arm, full_root_only):
        retained = [
            (key, candidate)
            for (key, candidate), memberships in evidence.items()
            if arm in memberships
            and (key, candidate) not in refuted
            and (not full_root_only or key not in root_hits)
        ]
        return {
            origin: dict(
                rewrites=sum(
                    origin == "all" or schedule[k]["origin"] == origin for k, _ in retained
                ),
                inputs=len(
                    {k for k, _ in retained if origin == "all" or schedule[k]["origin"] == origin}
                ),
            )
            for origin in ("all", "alloy4fun", "synthetic")
        }

    return dict(
        selection="Every credited residual discovery containing a cardinality operator in either endpoint. "
        "Stress queries keep the original declarations. Other registered discoveries were outside this probe.",
        discovery_proof_sha256=file_hash(proof),
        stress_sha256=file_hash(probes),
        distinct_surfaces=len(evidence),
        tested_surfaces=len(selected),
        arms={
            a: dict(
                registered=totals[a],
                outside_selection=totals[a] - counts[a]["tested"],
                counterexamples=counts[a]["refuted"],
                inconclusive=counts[a]["inconclusive"],
                by_scope_bitwidth=details[a],
                after_removing_observed_counterexamples=retained_counts(a, False),
                on_406_after_removing_observed_counterexamples=retained_counts(a, True),
            )
            for a in ARMS
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "evidence/v3.6/escape-residual")
    cli.add_argument("--proof", type=Path, required=True)
    cli.add_argument(
        "--full-root-ledger",
        type=Path,
        default=ROOT / "evidence/v3.6/escape-full-root/verified.jsonl.gz",
    )
    cli.add_argument(
        "--comparison",
        type=Path,
        help="Summary sealing the native discovery proof; defaults to "
        "search-comparison.json beside the proof",
    )
    cli.add_argument("--probes", type=Path, required=True)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    result = analyze(
        args.root,
        args.proof,
        args.probes,
        args.native,
        args.comparison or args.proof.parent / "search-comparison.json",
        args.full_root_ledger,
    )
    args.summary.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
