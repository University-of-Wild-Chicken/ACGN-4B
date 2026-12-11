#!/usr/bin/env python3
"""Count v3.7-trained discoveries and pair them against the v3.6-trained policies on the same v3.7 inputs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from frontier_discoveries import parent_clusters
from fullmenu_multiseed_statistics import (
    ARMS,
    SEEDS,
    counts,
    paired_hits,
    paired_interval,
    sign_summary,
    stress,
)
from v37_audit_native import schedule
from v37_search_stats import analyze
from v37_trained_audit import policies
from v37_training_audit import STUDY, TRANSFER


def paired_design(old, new, assigned, human, parents):
    result = {}
    for key, eligible in (("rewrites", assigned), ("human_hits", human)):
        clusters = [
            v for group in parents if (v := [k for k in group if k in eligible])
        ]
        require(
            set().union(*clusters) == eligible
            and sum(map(len, clusters)) == len(eligible),
            "Parent partition changed",
        )
        left, right = [], []
        shifts = Counter()
        for seed in SEEDS:
            for sign, store, dest in ((-1, old, left), (1, new, right)):
                count = Counter(k for k, n in store[seed] if k in eligible)
                if key == "human_hits":
                    count = Counter(list(count))
                dest.append(sum(count.values()))
                for k, v in count.items():
                    shifts[k] += sign * v
        s = sign_summary(left, right)
        s["mean_old"] = s.pop("mean_rloo")
        s["mean_new"] = s.pop("mean_escape")
        s.update(
            interval95=paired_interval(clusters, shifts), parent_clusters=len(clusters)
        )
        result[key] = s
    return result


def replay_pairs(root, joint_bad):
    groups = {a: {s: {} for s in SEEDS} for a in ARMS}
    removed = Counter()
    for r in rows(root / "audit/pairs.jsonl.gz"):
        key = r["input_key"], r["normalized_candidate"]
        if r["pooled_stress"] == "counterexample":
            require(
                key in joint_bad, "Counterexample missing from native joint witness set"
            )
            continue
        if key in joint_bad:
            for label in r["arms"]:
                removed[label] += 1
            continue
        for label, trace in r["arms"].items():
            seed, arm = label.split("/")
            records = groups[arm][int(seed)]
            require(key not in records, "Duplicate normalized discovery")
            records[key] = trace["candidate"], trace["stage"]
    return groups, removed


def initial_prompts(root):
    # Each independent six-arm audit already checks these match for every arm and seed.
    out = {}
    for d in rows(root / f"seed-{SEEDS[0]}" / ARMS[0] / "draws.jsonl.gz"):
        if d["residual_slot"] == 1:
            g = d["generation"]
            require(
                d["stage"] == "model" and d["input_key"] not in out,
                "Invalid first neural draw",
            )
            out[d["input_key"]] = [
                g[k]
                for k in (
                    "prompt_sha256",
                    "bm25_example_ids",
                    "padded_width",
                    "blocked_tokens_sha256",
                )
            ]
    return out


def cross_training(study):
    allocation = read(TRANSFER / "handoff.json")["allocation"]
    human = {r["input_key"] for r in allocation if r["origin"] == "alloy4fun"}
    assigned = {r["input_key"] for r in allocation}
    old_prompts, new_prompts = initial_prompts(TRANSFER), initial_prompts(study)
    require(
        old_prompts == new_prompts and set(old_prompts) == assigned,
        "The two training comparisons used different first prompts",
    )
    old_paths = read(TRANSFER / "audit/summary.json")["seed_path_sha256"]
    require(
        read(study / "audit/summary.json")["seed_path_sha256"] == old_paths,
        "The search RNG schedule changed between training comparisons",
    )
    designs = (("v36_trained", TRANSFER), ("v37_trained", study))
    witness_sets = {
        version: {(k, n) for k, n, text in stress(folder / "audit/stress.jsonl.gz")[1]}
        for version, folder in designs
    }
    bad = set.union(*witness_sets.values())
    pairs = {}
    extra_removed = {}
    inputs = schedule()
    parents = parent_clusters(inputs)
    src = {}
    for version, folder in designs:
        pairs[version], added = replay_pairs(folder, bad)
        extra_removed[version] = {
            f"{s}/{a}": added[f"{s}/{a}"] for s in SEEDS for a in ARMS
        }
        src[version] = {
            p: file_hash(folder / p)
            for p in (
                "audit/pairs.jsonl.gz",
                "audit/stress.jsonl.gz",
                "audit/SHA256SUMS",
            )
        }
    seed_rows = {}
    paired = {}
    for arm in ARMS:
        left = pairs["v36_trained"][arm]
        right = pairs["v37_trained"][arm]
        paired[arm] = paired_design(left, right, assigned, human, parents)
        for seed in SEEDS:
            a, b = left[seed], right[seed]
            l, r = counts(a, human), counts(b, human)
            seed_rows.setdefault(str(seed), {})[arm] = dict(
                v36_trained=l,
                v37_trained=r,
                difference={k: r[k] - l[k] for k in l},
                shared_pairs=len(a.keys() & b.keys()),
                old_only_pairs=len(a.keys() - b.keys()),
                new_only_pairs=len(b.keys() - a.keys()),
                paired_human=paired_hits(a, b, human),
            )
    return dict(
        comparison="For both training releases, replay the three archived pairs of runs on the same v3.7 residual. "
        "Reject any input/normalized-candidate pair refuted in either v3.7 cardinality study. "
        "Changes are newly v3.7-trained minus earlier v3.6-trained. Parent intervals condition on these trained checkpoints and search seeds.",
        matched_search_seeds_sha256=old_paths,
        first_prompts_and_masks_sha256=sha256(
            json.dumps(old_prompts, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        cohort_inputs=len(assigned),
        human_inputs=len(human),
        seeds=seed_rows,
        paired=paired,
        distinct_witnessed_pairs={
            version: len(w) for version, w in witness_sets.items()
        },
        union_witnessed_pairs=len(bad),
        extra_exclusions_beyond_each_publication=extra_removed,
        sources=src,
    )


def output(path, result, publish):
    if publish:
        partial = path.with_suffix(".partial")
        write(partial, result)
        partial.replace(path)
    else:
        require(read(path) == result, f"Recount differs from {path}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    entries = policies(args.study)
    report = analyze(
        args.study,
        shared=TRANSFER,
        adapter_sha256={a: e["adapter_sha256"] for a, e in entries.items()},
        training_baseline="v3.7",
    )
    cross = cross_training(args.study)
    for s, group in cross["seeds"].items():
        for a, row in group.items():
            require(
                row["v37_trained"]["rewrites"]
                + cross["extra_exclusions_beyond_each_publication"]["v37_trained"][
                    f"{s}/{a}"
                ]
                == report["seeds"][s][a]["rewrites"],
                "Fresh count disagrees with joint replay",
            )
            require(
                row["v36_trained"]["rewrites"]
                + cross["extra_exclusions_beyond_each_publication"]["v36_trained"][
                    f"{s}/{a}"
                ]
                == read(TRANSFER / "statistics.json")["seeds"][s][a]["rewrites"],
                "Historical count disagrees with joint replay",
            )
    report["sensitivity"]["also_remove_shared_v37_transfer_witnesses"] = cross[
        "extra_exclusions_beyond_each_publication"
    ]["v37_trained"]
    output(args.study / "training-comparison.json", cross, args.write)
    output(args.study / "statistics.json", report, args.write)
    print(report["fresh_only"])
