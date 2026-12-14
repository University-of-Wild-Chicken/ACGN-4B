#!/usr/bin/env python3
"""Draw the three paired seed trajectories from the sealed shared-frontier study."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

STUDY = Path(__file__).resolve().parents[1] / "evidence/v3.7/sft-mix"
SEAL = "e671f4f416c9cf6017a9f2a8bbb50faddbf7052008f553ac05776aeba008d348"
SEEDS = (7497, 7498, 7499)
POLICIES = ("sft-only", "sft-mix", "sft-rlvr")
LABELS = ("SFT only", "50/50 mix", "RLVR child")
SERIES = (("#1f5f92", "o", "-"), ("#ae4c13", "s", (0, (4, 2))), ("#35725a", "^", (0, (1, 1.6))))
INK = "#19293d"
MUTED = "#405369"


def checked(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Evidence checksum mismatch for {path}")
    return data


def read_results():
    manifest = checked(STUDY / "SHA256SUMS", SEAL).decode()
    pins = {name: sha for sha, name in (s.split("  ", 1) for s in manifest.splitlines())}
    plan, data = (
        json.loads(checked(STUDY / name, pins[name]))
        for name in ("design.json", "comparison/summary.json")
    )
    if (
        plan["seeds"] != data["seeds"]
        or tuple(data["seeds"]) != SEEDS
        or data["design_sha256"] != pins["design.json"]
        or plan["draws_per_seed_arm"] != 5192
        or plan["draws_per_member"] != 2596
        or plan["mutation_slots_per_seed_arm"] != 15576
        or plan["residual_predicates"] != 409
        or plan["human_residual_predicates"] != 217
    ):
        raise ValueError("Changed study cohort, budget, or search seeds")
    panels = []
    for metric, unit in (("strict_outside", "pairs"), ("strict_outside_humans", "human_inputs")):
        values = []
        for arm in POLICIES:
            paired = data["paired"][arm][metric]
            counts = [data["runs"][f"{s}/{arm}"]["strict_outside"][unit] for s in SEEDS]
            if counts != paired["per_seed"] or not isclose(mean(counts), paired["mean"]):
                raise ValueError(f"Mismatch between paired and run-level counts for {metric} in {arm}")
            values.append(counts)
        panels.append(values)
    return panels


def panel(ax, data, title, limits, ticks, above):
    ax.set_xlim(-0.37, 2.37)
    ax.set_ylim(*limits)
    ax.set_yticks(ticks)
    ax.set_xticks(range(3), LABELS)
    ax.tick_params(length=0, labelsize=8, colors=MUTED, pad=4)
    ax.tick_params(axis="x", colors=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis="y", color="#c8d2de", linewidth=0.5, zorder=0)
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=9, pad=6, x=-0.118)
    for i, (line, (color, mark, style)) in enumerate(zip(zip(*data), SERIES)):
        ax.plot(
            range(3),
            line,
            color=color,
            marker=mark,
            linestyle=style,
            linewidth=1.25,
            markersize=5.5 if mark == "^" else 5,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=2,
        )
        for x, val in enumerate(line):
            # Place endpoint counts outside each trajectory and center counts above or below it.
            dx = (-5, 0, 5)[x]
            dy = (7 if i in above else -7) if x == 1 else 0
            if x == 2 and limits[0] == 250 and i != 2:
                dy = 3.5 if i == 0 else -3.5
            ax.annotate(
                str(val),
                (x, val),
                xytext=(dx, dy),
                textcoords="offset points",
                va="center",
                ha=("right", "center", "left")[x],
                fontsize=7.5,
                color=color,
                bbox=dict(boxstyle="square,pad=0.025", fc="white", ec="none"),
            )
    ax.add_patch(
        Rectangle(
            (-0.123, -0.373),
            1.123,
            0.16,
            transform=ax.transAxes,
            clip_on=False,
            facecolor="#edf2f6",
            edgecolor="none",
        )
    )
    ax.text(
        -0.108, -0.291, "Mean", transform=ax.transAxes, ha="left", va="center", color=MUTED, fontsize=7.5
    )
    for x, counts in enumerate(data):
        ax.text(
            x,
            -0.291,
            f"{mean(counts):.1f}",
            transform=ax.get_xaxis_transform(),
            color=INK,
            fontsize=8.7,
            fontweight="bold",
            ha="center",
            va="center",
        )


def render(output):
    pairs, humans = read_results()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65))
    fig.subplots_adjust(left=0.065, right=0.991, bottom=0.234, top=0.776, wspace=0.22)
    panel(
        axes[0],
        pairs,
        "(a)  Strict rewrites beyond symbolic support",
        (250, 375),
        range(260, 361, 20),
        above=(1, 2),
    )
    panel(
        axes[1],
        humans,
        "(b)  Human inputs with a strict hit (of 217)",
        (61, 94),
        range(65, 91, 5),
        above=(1, 2),
    )
    lines = [
        Line2D([], [], color=col, marker=mark, linestyle=style, markersize=4.8, linewidth=1.3)
        for col, mark, style in SERIES
    ]
    fig.legend(
        lines,
        [f"Seed {s}" for s in SEEDS],
        ncol=3,
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.995),
        handlelength=2.5,
        handletextpad=0.55,
        columnspacing=1.6,
    )
    fig.text(
        0.985,
        0.947,
        "5,192 neural draws per arm per seed",
        ha="right",
        va="center",
        color=MUTED,
        fontsize=8,
    )
    fig.savefig(output, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
