#!/usr/bin/env python3
"""Counterexample-filtered discovery curves at matched online search budgets."""
import argparse
from bisect import bisect_right
from math import isclose
from pathlib import Path
from statistics import mean

from audit_pivot32 import ROOT, read, require, rows
from escape_full_root import publish_json
from escape_resource_curves import AXES
from v37_comparison import ARMS, SEEDS


def measured_run(folder, accepted):
    summary = read(folder / "summary.json")
    protocol = read(folder / "protocol.json")
    offset = protocol["model_metadata"]["gpu_allocation_start_offset_s"]
    curves = {a: [] for a in AXES}
    hits, human_hits, reached_pairs = set(), set(), set()
    previous = (0,) * len(AXES)
    for slot, draw in enumerate(rows(folder / "draws.jsonl.gz"), 1):
        wall = draw["inclusive_cumulative_wall_s"]
        costs = (
            slot,
            wall,
            draw["cumulative_sat_calls"],
            draw["inclusive_cumulative_gpu_s"],
            wall - offset,
        )
        require(
            all(a <= b for a, b in zip(previous, costs)), "Nonmonotone search clock"
        )
        previous = costs
        if draw["discovery"]:
            key = draw["input_key"], draw["normalized_candidate"]
            if key in accepted:
                require(key not in reached_pairs, "Duplicate normalized credit")
                reached_pairs.add(key)
                hits.add(key[0])
                if accepted[key] == "alloy4fun":
                    human_hits.add(key[0])
                counts = (len(reached_pairs), len(hits), len(human_hits))
                for axis, cost in zip(AXES, costs):
                    curves[axis].append((cost, counts))
    expected = tuple(
        summary[k]
        for k in (
            "slots",
            "inclusive_elapsed_wall_s",
            "sat_calls",
            "inclusive_gpu_s",
            "reserved_gpu_s",
        )
    )
    require(
        reached_pairs == set(accepted)
        and all(isclose(a, b) for a, b in zip(previous, expected)),
        "Resource trace and published endpoints differ",
    )
    return curves, dict(zip(AXES, expected))


def aggregate(study):
    marks = {f"{seed}/{arm}": {} for seed in SEEDS for arm in ARMS}
    for record in rows(study / "audit/pairs.jsonl.gz"):
        if record["pooled_stress"] != "counterexample":
            for label in record["arms"]:
                marks[label][record["input_key"], record["normalized_candidate"]] = (
                    record["origin"]
                )
    traces = {}
    endpoints = {}
    for label, accepted in marks.items():
        seed, arm = label.split("/")
        traces[label], endpoints[label] = measured_run(
            study / f"seed-{seed}" / arm, accepted
        )
    result = {}
    for axis in AXES:
        ceiling = min(end[axis] for end in endpoints.values())
        points = []
        for pct in range(101):
            budget = ceiling * (pct / 100)
            by_arm = {}
            for arm in ARMS:
                outcomes = []
                for seed in SEEDS:
                    path = traces[f"{seed}/{arm}"][axis]
                    ix = bisect_right(path, budget, key=lambda event: event[0])
                    outcomes.append(path[ix - 1][1] if ix else (0, 0, 0))
                by_arm[arm] = dict(
                    zip(
                        ("rewrites", "hit_inputs", "human_hits"),
                        map(mean, zip(*outcomes)),
                    )
                )
            points.append(dict(cap=budget, arms=by_arm))
        result[axis] = points
    return dict(
        axes=result,
        continuation_endpoints=endpoints,
        definition="Mean over the three matched seeds at identical consumed budgets along each axis. The common cap is the smallest endpoint across the six runs. Inputs follow actual execution order. Curves credit completed outputs surviving the pooled larger-scope audit. Time and SAT calls exclude the shared CPU screen and post-search adjudication.",
    )


def plot(curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(8.1, 5.6), sharey=True, layout="constrained"
    )
    for ax, axis, scale, title in zip(
        axes.flat,
        AXES[:4],
        (1000, 60, 1000, 60),
        (
            "Continuation slots (thousands)",
            "Wall time (min)",
            "SAT calls (thousands)",
            "CUDA-stream time (min)",
        ),
    ):
        points = curves["axes"][axis]
        for arm, label, color, ls in zip(
            ARMS, ("Standard RLOO", "Escape RLOO"), ("#174d77", "#a44718"), ("-", "--")
        ):
            ax.step(
                [p["cap"] / scale for p in points],
                [p["arms"][arm]["rewrites"] for p in points],
                where="post",
                lw=1.7,
                c=color,
                ls=ls,
                label=label,
            )
        ax.set_xlabel(title)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ddd", lw=0.6)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean surviving rewrites")
    axes[0, 0].legend(loc="upper left", frameon=False, fontsize=9)
    fig.suptitle("Residual search on CanDis v3.7 · three matched search seeds")
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--study", type=Path, default=ROOT / "evidence/v3.7/full-menu-multiseed"
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    data = aggregate(args.study)
    output = args.study / "resource-curves.json"
    if args.write:
        publish_json(output, data)
        plot(data, args.study / "resource-curves.pdf")
    else:
        require(data == read(output), "Resource counts differ from stored trace")
