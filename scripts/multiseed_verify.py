#!/usr/bin/env python3
"""Native original-predicate replay and pooled adjudication of the registered three matched seeds."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_pivot32 import INPUTS, ROOT, file_hash, payload_hash, read, require, rows
from escape_families.cohort import emit_gzip
from fullmenu406_report import make_report, outcome_labels
from fullmenu406_verify import (
    CARDINALITY_TESTS,
    COMMIT,
    PIVOTS,
    STUDY,
    check_proof,
    generate_native,
    handoff,
)
from multiseed_ledger import NAMES, SEEDS, manifest, read_arm
from pivot_attrition import sealed_support

FRESH = ROOT / "evidence/v3.6/full-menu-multiseed"
DATA = (
    "bounded.jsonl.gz",
    "stress.jsonl.gz",
    "pairs.jsonl.gz",
    "per-input.jsonl.gz",
    "historical-witnesses.jsonl.gz",
    "summary.json",
)
HISTORICAL = {
    "full-menu-406/audit/stress.jsonl.gz": "43de93f4b980eabf83b475a67a00ebd67b17cacb0636df68d8dc084a81ccd225",
    "full-menu-406/cpu-audit/pairs.jsonl.gz": "8bec0d9e02233d098478205b6fac275729e2a1dd1a09bb2a635bb253332f044a",
    "escape-study/cardinality-probes.jsonl.gz": "f52ad1be102e3be62ff6caecd0d8c5552ead0e855ac38f7bb407ab4c33196fc1",
    "escape-families/pairs.jsonl.gz": "fd522df9bcf4a89ecd83791349e9f6b90d4bb1a7cf0c8db6b7e6c72bf83ea2cf",
}
HIST_7493 = "full-menu-406/audit/stress.jsonl.gz"


def historical_witnesses(claims):
    matches = defaultdict(list)
    inventory = {}
    for name, pin in HISTORICAL.items():
        path = ROOT / "evidence/v3.6" / name
        require(file_hash(path) == pin, f"Different historical witness source: {name}")
        all_refuted = set()
        matched = set()
        for line, event in enumerate(rows(path), 1):
            k, n = event["input_key"], event["normalized_candidate"]
            probes = (
                event["original_context_stress"]
                if "original_context_stress" in event
                else event["checks"]
            )
            failed = [v for v in probes if v.get("mismatch") is True]
            if not failed:
                continue
            all_refuted.add((k, n))
            if (k, n) not in claims:
                continue
            require(
                all(
                    c["solver"] == "sat4j"
                    and bool(c["assignments"])
                    and isinstance(c["source"], bool)
                    and isinstance(c["candidate"], bool)
                    and c["source"] != c["candidate"]
                    for c in failed
                ),
                "Missing concrete historical witness",
            )
            matched.add((k, n))
            matches[k, n].append(
                dict(
                    file=name,
                    line=line,
                    candidate=event["candidate"],
                    bounds=[[c["scope"], c["bitwidth"]] for c in failed],
                )
            )
        inventory[name] = dict(
            sha256=pin,
            historical_refuted_pairs=len(all_refuted),
            keys_also_credited_in_fresh_arms=len(matched),
        )
    return matches, inventory


def sensitivity(pairs, inputs, refs):
    """Annotate alternative refutation pools without changing the fresh pooled primary verdict."""
    changes = defaultdict(lambda: defaultdict(set))
    for r in pairs:
        k, n = r["input_key"], r["normalized_candidate"]
        historical = refs.get((k, n), [])
        r["prior_7493_counterexample"] = any(e["file"] == HIST_7493 for e in historical)
        r["any_prior_counterexample"] = bool(historical)
        within = defaultdict(list)
        for arm_id, trace in r["arms"].items():
            seed, _ = arm_id.split("/")
            within[seed].append(trace["credited_surface_stress"])
        r["within_seed_stress"] = {s: outcome_labels(v) for s, v in within.items()}
        registration = r["pooled_stress"] != "counterexample"
        for arm_id in r["arms"]:
            p = k, n
            seed, _ = arm_id.split("/")
            keep_within = r["within_seed_stress"][seed] != "counterexample"
            change = changes[arm_id]
            if keep_within:
                change["within_seed"].add(p)
            if registration:
                require(
                    keep_within,
                    "Within-seed counterexample escaped the cross-seed pool",
                )
                change["pooled"].add(p)
                if not r["prior_7493_counterexample"]:
                    change["with_7493"].add(p)
                if not historical:
                    change["with_all_prior"].add(p)
    phases = ("within_seed", "pooled", "with_7493", "with_all_prior")
    result = {}
    for arm_id, phasesets in changes.items():
        metrics = {}
        for phase in phases:
            reference = (
                phasesets["pooled"]
                if phase in ("with_7493", "with_all_prior")
                else phasesets["within_seed"]
            )
            metrics[phase] = {}
            for o in ("all", "alloy4fun", "synthetic"):
                eligible = {
                    k for k, r in inputs.items() if o == "all" or r["origin"] == o
                }
                selected = {(k, n) for k, n in phasesets[phase] if k in eligible}
                earlier = {(k, n) for k, n in reference if k in eligible}
                hits = {k for k, n in selected}
                metrics[phase][o] = dict(
                    discoveries=len(selected),
                    hit_inputs=len(hits),
                    extra_removed_pairs=len(earlier - selected),
                    extra_lost_inputs=len({k for k, n in earlier} - hits),
                )
        result[arm_id] = metrics
    return result


def path_digest(records):
    h = sha256()
    for (k, slot), value in sorted(records.items()):
        h.update(f"{k}/{slot}/{value}\n".encode())
    return h.hexdigest()


def check_plan(plan, receipts):
    for name, adapter in (("rloo-all", "rloo"), ("escape-all", "escape-rloo")):
        weights = (
            ROOT
            / "replication/adapters"
            / adapter
            / "adapter/adapter_model.safetensors"
        )
        require(
            file_hash(weights) == plan["adapter_sha256"][name],
            "Different frozen adapter weights",
        )
    require(
        tuple(plan["independent_search_seeds"]) == SEEDS
        and plan["allocation_seed"] == 7493
        and plan["historical_seed"] == 7493
        and plan["frozen_acgn"] == COMMIT
        and plan["inputs"] == 406
        and plan["human_inputs"] == 216
        and plan["generated_inputs"] == 190
        and plan["run_order"] == [list(NAMES), list(reversed(NAMES)), list(NAMES)]
        and [tuple(x) for x in plan["larger_bounds"]] == list(CARDINALITY_TESTS)
        and plan["cpu_screen_draws_sha256"] == receipts["cpu_draws_sha256"]
        and plan["cpu_verified_sha256"] == receipts["full_root_verified_sha256"]
        and plan["full_menu_native_sha256"] == receipts["full_root_native_sha256"]
        and plan["source_schedule_sha256"]
        == payload_hash(INPUTS / "schedules/heldout.jsonl"),
        "Different registered study or warm handoff",
    )


def audit(root, common, out, native):
    inputs, refs, warm, visited, receipts = handoff(common)
    # A reproduction directory can contain only the six arm ledgers; the registration ships with the artifact.
    protocol = root / "protocol.json"
    plan_text = root / "statistical-plan.md"
    if not protocol.exists():
        protocol = FRESH / protocol.name
    if not plan_text.exists():
        plan_text = FRESH / plan_text.name
    plan = read(protocol)
    check_plan(plan, receipts)
    require(
        file_hash(protocol)
        == "8901588feeddad9035efb05137ffccfbd0ad92dc2ea86c0b69c790405cfcadbc"
        and file_hash(plan_text)
        == "4d17f4d67172915d4ae493f3f9d9663bb513cde878f567d98bd382a68f7b63f9",
        "Registered protocol or statistical plan differs from the pre-run copy",
    )
    claims, surfaces, budgets, arm_files = defaultdict(dict), {}, {}, {}
    control_prompts = environment = None
    seed_paths = {}
    previous_paths = []
    for seed in SEEDS:
        pair_path = None
        for name in NAMES:
            directory = root / f"seed-{seed}" / name
            label = f"{seed}/{name}"
            budgets[label], arm_files[label], prompts, paths, env = read_arm(
                directory,
                name,
                seed,
                plan,
                inputs,
                refs,
                warm,
                visited,
                receipts,
                claims,
                surfaces,
            )
            require(
                control_prompts is None or control_prompts == prompts,
                "A first prompt, width or BM25 example differs",
            )
            control_prompts = prompts
            require(
                environment is None or env == environment,
                "Changed runtime or executed search policy between arms",
            )
            environment = env
            require(
                pair_path is None or paths == pair_path,
                "Search streams are unmatched within a pair",
            )
            pair_path = paths
        require(
            all(
                set(pair_path) == set(old)
                and all(s != old[k] for k, s in pair_path.items())
                for old in previous_paths
            ),
            "A fresh seed reused an earlier pseudorandom stream",
        )
        previous_paths.append(pair_path)
        seed_paths[str(seed)] = path_digest(pair_path)
    out.mkdir(parents=True, exist_ok=True)
    if native:
        generate_native(out, inputs, refs, surfaces)
    else:
        manifest(out, DATA)
    stress, borderline = check_proof(out, inputs, refs, surfaces)
    pairs, by_input, summary = make_report(
        inputs,
        claims,
        stress,
        budgets,
        sealed_support(PIVOTS),
        tuple(budgets),
        CARDINALITY_TESTS,
    )
    historical, hist_inventory = historical_witnesses(claims)
    alternatives = sensitivity(pairs, inputs, historical)
    history_rows = [
        dict(input_key=k, normalized_candidate=n, witnesses=v)
        for (k, n), v in sorted(historical.items())
    ]
    # Keep a compact direct link to each per-seed arms comparison in the cross-seed report.
    deltas = {}
    for seed in SEEDS:
        label = f"{seed}/escape-all_minus_{seed}/rloo-all"
        deltas[str(seed)] = {phase: v[label] for phase, v in summary["paired"].items()}
    summary.pop("paired")
    query_grid = {}
    for idx, (scope, width) in enumerate(CARDINALITY_TESTS):
        counts = Counter(r["checks"][idx] for r in stress.values() if r["checks"])
        query_grid[f"{scope}/{width}"] = {
            key: counts[key]
            for key in ("unsat", "counterexample", "timeout", "worker_failure")
        }
    summary.update(
        acgn=COMMIT,
        seed_paired=deltas,
        sensitivity=alternatives,
        handoff=receipts,
        arm_files=arm_files,
        runtime=environment,
        claim_slot_exposures=sum(
            len(v) for r in surfaces.values() for v in r["claims"].values()
        ),
        fresh_seed_path_sha256=seed_paths,
        unique_submitted_exact_surfaces=len(surfaces),
        unique_credited_exact_surfaces=len(stress),
        borderline=borderline,
        independent_submission_exposures=sum(
            len(d["claims"]) for d in surfaces.values()
        ),
        stress_surfaces=dict(
            sorted(Counter(d["outcome"] for d in stress.values()).items())
        ),
        fresh_pair_stress=dict(
            sorted(Counter(d["pooled_stress"] for d in pairs).items())
        ),
        stress_queries_by_bound=query_grid,
        historical_witness_inventory=hist_inventory,
        historical_7493_published_result_unchanged=True,
        protocol_sha256=file_hash(protocol),
        statistical_plan_sha256=file_hash(plan_text),
        verifier_files={
            str(p.relative_to(ROOT)): file_hash(p)
            for p in (
                ROOT / "scripts" / name
                for name in (
                    "multiseed_verify.py",
                    "multiseed_ledger.py",
                    "fullmenu406_verify.py",
                    "fullmenu406_report.py",
                    "audit_pivot32.py",
                    "escape_full_root.py",
                    "escape_families/cohort.py",
                    "escape_families/stress.py",
                    "escape_families/EscapeTerms.java",
                )
            )
        },
        bounded_sha256=file_hash(out / "bounded.jsonl.gz"),
        stress_sha256=file_hash(out / "stress.jsonl.gz"),
    )
    reports = {
        "pairs.jsonl.gz": pairs,
        "per-input.jsonl.gz": by_input,
        "historical-witnesses.jsonl.gz": history_rows,
    }
    if native:
        for name, records_out in reports.items():
            emit_gzip(out / name, records_out)
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (out / "SHA256SUMS").write_text(
            "".join(f"{file_hash(out / n)}  {n}\n" for n in DATA)
        )
    else:
        require(
            all(list(rows(out / n)) == values for n, values in reports.items())
            and read(out / "summary.json") == summary,
            "Offline reconstruction differs from evidence",
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=FRESH,
        help="Registered protocol and six completed arms",
    )
    parser.add_argument(
        "--common", type=Path, default=STUDY, help="Common sealed CPU handoff"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination for audit evidence (default ROOT/audit)",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="Repeat native verification of every submitted spelling",
    )
    args = parser.parse_args()
    audit(args.root, args.common, args.output or args.root / "audit", args.native)
