#!/usr/bin/env python3
"""Compare continuation outcomes under identical online budgets after the shared CPU screen."""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path

from audit_pivot32 import ROOT, read, require
from escape_baseline import load_draws

ARMS = ("residual-rloo-discoveries", "residual-rloo-all", "residual-escape-all")
AXES = ("slots", "wall_s", "sat_calls", "cuda_stream_s", "reserved_gpu_s")
LABELS = (
    "RLOO, discoveries blocked",
    "RLOO, all samples blocked",
    "Escape RLOO, all samples blocked",
)


def trace(folder):
    summary, draws = load_draws(folder)
    allocation_delay = read(folder / "protocol.json")["model_metadata"][
        "gpu_allocation_start_offset_s"
    ]
    require(summary["complete_dataset"], "Incomplete residual search")
    seen = set()
    data = []
    previous = [0] * len(AXES)
    for slot, d in enumerate(draws, 1):
        wall = d["inclusive_cumulative_wall_s"]
        resources = (
            slot,
            wall,
            d["cumulative_sat_calls"],
            d["inclusive_cumulative_gpu_s"],
            wall - allocation_delay,
        )
        require(
            all(a <= b for a, b in zip(previous, resources)),
            "Online resource counter moved backwards",
        )
        previous = resources
        if d["discovery"]:
            seen.add(d["input_key"])
            data.append((resources, len(seen)))
    require(
        len(data) == summary["discoveries"] and len(seen) == summary["inputs_hit"],
        "Trace count disagrees",
    )
    expected = (
        summary["slots"],
        summary["inclusive_elapsed_wall_s"],
        summary["sat_calls"],
        summary["inclusive_gpu_s"],
        summary["reserved_gpu_s"],
    )
    require(all(math.isclose(a, b) for a, b in zip(previous, expected)), "Trace endpoint disagrees")
    return data, expected


def plot(traces, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.8), sharey=True, layout="constrained")
    labels = (
        "Allocated continuation slots",
        "Elapsed continuation time (min)",
        "SAT4J calls (thousands)",
        "CUDA-stream time (min)",
    )
    scale = (1, 60, 1000, 60)
    for i, ax in enumerate(axes.flat):
        for name, label, color, style in zip(
            ARMS, LABELS, ("#375c94", "#b25b27", "#147b66"), ("-", "--", "-.")
        ):
            data, end = traces[name]
            xs = [0, *(resources[i] / scale[i] for resources, _ in data), end[i] / scale[i]]
            ys = [0, *range(1, len(data) + 1), len(data)]
            ax.step(xs, ys, where="post", color=color, linestyle=style, lw=1.5, label=label)
        ax.set_xlabel(labels[i])
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#d8d8d8", lw=0.6)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        if i % 2 == 0:
            ax.set_ylabel("Additional verified rewrites")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="upper left", frameon=False)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def curves(root, figure=None):
    traces = {name: trace(root / name) for name in ARMS}
    cpu, _ = load_draws(root / "cpu-screen")
    result = {}
    for j, axis in enumerate(AXES):
        common = min(end[j] for _, end in traces.values())
        curve = []
        for i in range(101):
            cap = i * common / 100
            point = {}
            for name, (data, end) in traces.items():
                n = bisect_right(data, cap, key=lambda entry: entry[0][j])
                point[name] = dict(rewrites=n, inputs=data[n - 1][1] if n else 0)
            curve.append(dict(cap=cap, arms=point))
        result[axis] = curve
    if figure:
        plot(traces, figure)
    return dict(
        definition="Continuation resources start after the shared CPU screen. Each curve credits only "
        "completed discoveries. All three policies use the same cap on a given axis; other resources "
        "are unconstrained. Intervals between recorded costs use the previous discovery count.",
        shared_cpu=dict(
            wall_s=cpu["inclusive_elapsed_wall_s"],
            sat_calls=cpu["sat_calls"],
            slots=20768,
            discoveries=1065,
            inputs=208,
            gpu_s=0,
        ),
        endpoints={name: dict(zip(AXES, end)) for name, (_, end) in traces.items()},
        common_caps=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT / "evidence/v3.6/escape-residual")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--figure", type=Path, help="Write a publication-size PDF of the full measured curves"
    )
    args = cli.parse_args()
    result = curves(args.root, args.figure)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
