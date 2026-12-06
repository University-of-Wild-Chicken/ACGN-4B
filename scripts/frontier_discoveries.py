#!/usr/bin/env python3
"""Replay positive surfaces and report origin-specific, paired differences for completed frontier arms."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from itertools import combinations
import json
import random
from pathlib import Path
import sys
import tempfile

from audit_pivot32 import (COMMIT, INPUTS, ROOT, decision, eligible_at_three, file_hash, indexed,
                           payload_hash, read, require, rows)
sys.path.insert(0, str(ROOT))
from replicate import CLASSES, NORMALIZER, RELEASE, SEMANTIC
from pivot_attrition import sealed_support
from rl.equality_explorer import transfer_check
from rl.equality_explorer.data import alpha_key, digest as hash_text
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

BUDGETS = (1, 4, 8, 16, 32)
BASE = ROOT / "evidence/v3.6/pivot-search-32"


def collect(directories, inputs):
    supports = sealed_support(BASE)
    surfaces = {}
    metrics, credited = {}, {}
    source = {}
    for folder in directories:
        summary = read(folder / "summary.json")
        arm = summary["arm"]
        require(summary["complete"] and arm not in metrics and summary["inputs"] == len(inputs) and
                summary["budget"] == max(BUDGETS) and file_hash(folder / "draws.jsonl.gz") == summary["draws_sha256"],
                "Incomplete, duplicate or changed arm")
        source[arm] = summary["draws_sha256"]
        agg, sets, reached = defaultdict(Counter), {}, defaultdict(set)
        prior_hit = set()
        for d in rows(folder / "draws.jsonl.gz"):
            key, dest, slot = d["input_key"], d["normalized_candidate"], d["ordinal"]
            origin = inputs[key]["origin"]
            pair = key, dest
            off_menu = dest is not None and dest not in supports[key]
            first = d["discovery"] and key not in prior_hit
            if d["discovery"]:
                prior_hit.add(key)
                require(pair not in sets, "Duplicate credit")
                sets[pair] = slot
            if d["discovery"] or d["possible_discovery"]:
                expected = dest, "verified" if d["discovery"] else "unresolved"
                require(surfaces.setdefault((key, d["candidate"]), expected) == expected,
                        "Inconsistent surface outcome")
            for budget in BUDGETS:
                if slot > budget:
                    continue
                for label in ("all", origin):
                    idx = label, budget
                    agg[idx].update(slots=1, executed=d["stage"] != "exhausted", typed=d["typed"] is True,
                                    repeats=d["typed"] is True and not d["first_output"],
                                    discoveries=d["discovery"], unresolved_draws=d["possible_discovery"],
                                    outside_unrestricted_menu=d["discovery"] and off_menu,
                                    model_draws=d["stage"] == "model",
                                    model_typed=d["stage"] == "model" and d["typed"] is True,
                                    model_typed_repeats=d["stage"] == "model" and d["typed"] is True and not d["first_output"],
                                    first_discovery_by_model=first and d["stage"] == "model",
                                    first_discovery_by_off_menu_model=first and off_menu and d["stage"] == "model",
                                    model_discoveries=d["discovery"] and d["stage"] == "model",
                                    model_pivots=d["discovery"] and off_menu and d["stage"] == "model")
                    if d["discovery"]:
                        reached[idx, "any"].add(key)
                        if off_menu:
                            reached[idx, "off_menu"].add(key)
                            if d["stage"] == "model":
                                reached[idx, "model"].add(key)
        metrics[arm] = {}
        for (label, budget), counts in agg.items():
            counts.update(inputs_with_discovery=len(reached[(label,budget), "any"]),
                          inputs_outside_unrestricted_menu=len(reached[(label,budget), "off_menu"]),
                          inputs_with_model_pivot=len(reached[(label,budget), "model"]))
            require(label != "all" or counts["discoveries"] == summary["hit_at"][str(budget)]["discoveries"],
                    "Tally differs")
            metrics[arm].setdefault(label, {})[budget] = counts
        credited[arm] = sets
    return source, metrics, credited, surfaces


def paired(left, right, origins):
    def counts(a, b):
        return dict(left_only=len(a-b), shared=len(a & b), right_only=len(b-a))
    result = {}
    for label in ("all", "alloy4fun", "synthetic"):
        ls = {p for p in left if label == "all" or origins[p[0]] == label}
        rs = {p for p in right if label == "all" or origins[p[0]] == label}
        result[label] = dict(pairs=counts(ls, rs), inputs=counts({k for k, _ in ls}, {k for k, _ in rs}))
    return result


def parent_clusters(inputs):
    data = indexed(rows(INPUTS / "cohort/dataset/examples.jsonl"), "id")
    groups = defaultdict(list)
    for key, row in inputs.items():
        doc = data[row["id"]]
        human = data[doc["parent_id"]] if row["origin"] == "synthetic" else doc
        parent = hash_text(alpha_key(human["context"] + " " + human["source"]))
        require(inputs[parent]["origin"] == "alloy4fun", "Missing human cluster")
        groups[parent].append(key)
    return [groups[k] for k in sorted(groups)]


def interval(left, right, clusters):
    # Keep variants with their human predicate and pair the arms in each resample.
    counts_left = Counter(k for k, _ in left)
    counts_right = Counter(k for k, _ in right)
    ds, hs = [], []
    for cluster in clusters:
        ds.append(sum(counts_right[k] - counts_left[k] for k in cluster))
        hs.append(sum(int(k in counts_right) - int(k in counts_left) for k in cluster))
    rng = random.Random(7493)
    samples_d, samples_h = [], []
    for _ in range(10000):
        ix = rng.choices(range(len(clusters)), k=len(clusters))
        samples_d.append(sum(ds[i] for i in ix))
        samples_h.append(sum(hs[i] for i in ix))
    def bounds(xs):
        xs.sort()
        return [xs[249], xs[9749]]
    return dict(rewrites_delta=sum(ds), rewrites_interval95=bounds(samples_d),
                hit_inputs_delta=sum(hs), hit_inputs_interval95=bounds(samples_h))


def checks(surfaces, inputs, refs, output):
    verify_build(CLASSES, NORMALIZER, RELEASE)
    with ExitStack() as stack:
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        verifier = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        wider = transfer_check.Worker(transfer_check.build(temp, RELEASE), 60)
        stack.callback(wider.close)
        raw = stack.enter_context(output.open("wb"))
        sink = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0))
        for (key, candidate), (dest, expected) in sorted(surfaces.items()):
            r = inputs[key]
            n = norm.normalize(r["context"], candidate)
            v = checked_native(verifier, r, candidate, SEMANTIC)
            require(dest == n["normalized_sha256"] and n["ast_sha256"] == v.get("candidate_ast_sha256"), "AST differs")
            case = dict(input_key=key, candidate=candidate, normalized_candidate=dest, unresolved=n.get("unresolved_obligations", []),
                        scope3=v, scopes4_5=None)
            if eligible_at_three(case, refs[key]):
                case["scopes4_5"] = wider.check({**r, "candidate": candidate})["checks"]
            result = decision(case, refs[key])
            if expected == "verified":
                require(result == "verified", "Independent native replay failed for a credited surface")
            sink.write((json.dumps(case, sort_keys=True) + "\n").encode())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arms", type=Path, nargs="+")
    cli.add_argument("--proof", type=Path, required=True)
    cli.add_argument("--summary", type=Path, required=True)
    cli.add_argument("--native", action="store_true", help="Generate an independent replay of all credited and unresolved surfaces")
    args = cli.parse_args()
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    receipt = read(BASE / "audit/receipt.json")
    path = BASE / "audit/references.json"
    require(file_hash(path) == receipt["audit_files"]["references.json"], "Teacher or input exclusions changed")
    refs = read(path)
    source, metrics, discoveries, surfaces = collect(args.arms, inputs)
    if args.native:
        partial = args.proof.with_suffix(".partial")
        checks(surfaces, inputs, refs, partial)
        partial.replace(args.proof)
    replayed, originally_unresolved = {}, []
    for c in rows(args.proof):
        key = c["input_key"]
        s = key, c["candidate"]
        require(s not in replayed, "Repeated proof surface")
        require(s in surfaces and c["normalized_candidate"] == surfaces[s][0], "Unregistered surface or changed normalization")
        result = decision(c, refs[key])
        if surfaces[s][1] == "verified":
            require(result == "verified", "Invalid independent proof for a credited discovery")
        else:
            originally_unresolved.append(dict(input_key=key, candidate=c["candidate"], normalized_candidate=c["normalized_candidate"],
                                              independent_outcome=result))
        replayed[s] = c["normalized_candidate"], surfaces[s][1]
    require(surfaces == replayed, "Missing or extraneous proof surfaces")
    origin = {k: r["origin"] for k, r in inputs.items()}
    historical = BASE / "menus/membership.jsonl"
    historical_digest = read(BASE / "menus/summary.json")["membership_sha256"]
    require(payload_hash(historical) == historical_digest, "Direct membership archive changed")
    off_menu = {(r["input_key"], r["normalized_candidate"]) for r in rows(historical) if r["raw_membership"] == "outside"}
    require(len(off_menu) == 55, "Different direct-only pivot cohort")
    # Compare the legacy model pivots to *all* discoveries in each measured arm.
    legacy = {arm: {k: paired(off_menu, {p for p, slot in discovered.items() if slot <= k}, origin)
                    for k in (8, 32)} for arm, discovered in discoveries.items()}
    comparisons, intervals = {}, {}
    clusters = parent_clusters(inputs)
    for a, b in combinations(discoveries, 2):
        comparisons[f"{a} / {b}"] = {k: paired({p for p,s in discoveries[a].items() if s <= k},
                                                {p for p,s in discoveries[b].items() if s <= k}, origin) for k in BUDGETS}
        intervals[f"{b} minus {a}"] = interval(discoveries[a], discoveries[b], clusters)
    result = dict(commit=COMMIT, schedule_sha256=payload_hash(INPUTS / "schedules/heldout.jsonl"),
                  draw_sha256=source, independent_proof_sha256=file_hash(args.proof),
                  unique_positive_surfaces=sum(status == "verified" for _, status in surfaces.values()),
                  unique_unresolved_surfaces=sum(status == "unresolved" for _, status in surfaces.values()),
                  unresolved_replays=originally_unresolved, distinct_pairs=len(set().union(*discoveries.values())),
                  metrics=metrics, paired=comparisons, paired_at32_intervals=intervals,
                  legacy_eight_draw_outside_raw_menu_vs_new_arms=legacy,
                  bootstrap=dict(resamples=10000, seed=7493, human_parent_clusters=len(clusters),
                                 estimand="right minus left within observed families and seed, parent plus generated relatives resampled jointly"))
    args.summary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
