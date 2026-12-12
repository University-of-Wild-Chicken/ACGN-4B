"""Render the fresh-seed evaluation and cost curves from sealed aggregates."""

from pathlib import Path
import json
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence/v3.7"
ARMS = ["untuned", "rloo-all", "hard-a", "hard-b"]
NAMES = ["Untuned", "Standard RLOO", "Hard RLVR", "ReST + Hard RLVR"]
COLORS = ["#5D697A", "#3369B1", "#B05B16", "#00705F"]
STYLES = ["dotted", "dashed", "dashdot", "solid"]
INK = "#142D3B"
MID = "#42596A"
GRID = "#DBE3E8"


def generate(out):
    data = json.loads((EVIDENCE / "hard-residual/audit/summary.json").read_text())[
        "estimates"
    ]["fresh"]
    curves = json.loads(
        (EVIDENCE / "hard-sensitivity/resource-curves.json").read_text()
    )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelcolor": MID,
            "xtick.color": MID,
            "ytick.color": MID,
            "text.color": INK,
            "axes.edgecolor": GRID,
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(13.2, 8.4), facecolor="white")
    fig.text(
        0.053,
        0.937,
        "Learning from verified rewrites expands human coverage",
        fontsize=22,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.895,
        "Frozen CanDis v3.7   /   409 CPU misses   /   Fresh seeds 7497–7499   /   5,192 neural draws and 15,576 mutation slots per run",
        fontsize=11,
        color=MID,
    )
    for j, (field, title, end) in enumerate(
        [
            ("human_hits", "Human inputs reached  /  217", 105),
            ("human_direct", "Human direct pivots", 166),
            ("clean", "Filtered rewrites", 395),
        ]
    ):
        ax = fig.add_axes([0.173 + 0.276 * j, 0.565, 0.228, 0.242])
        ax.set_title(title, loc="left", pad=10, fontsize=11)
        ax.set_xlim(0, end)
        ax.set_yticks(range(4), NAMES if not j else [""] * 4, fontweight="bold")
        ax.set_ylim(3.5, -0.5)
        ax.xaxis.set_major_locator(mt.MaxNLocator(5))
        ax.grid(axis="x", color=GRID, linewidth=0.65)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        for i, a in enumerate(ARMS):
            x = data[a][field]
            lo, hi = x["interval95"]
            y = x["mean"]
            ax.plot([lo, hi], [i, i], lw=2, color=COLORS[i], solid_capstyle="round")
            ax.scatter(y, i, s=60, facecolor=COLORS[i], edgecolor="white", zorder=3)
            ax.text(
                hi + end * 0.025,
                i,
                f"{y:.1f}",
                color=COLORS[i],
                weight="bold",
                va="center",
            )
    fig.text(
        0.055,
        0.488,
        "Dots show the three-seed mean. Lines give pointwise 95% intervals from 10,000 paired resamples of human parents and their variants.",
        color=MID,
    )
    fig.text(
        0.055,
        0.424,
        "Filtered rewrites at a common search budget",
        fontsize=14,
        fontweight="bold",
    )
    handles = [
        Line2D([0], [0], lw=2.5, color=c, ls=ls, label=name)
        for name, c, ls in zip(NAMES, COLORS, STYLES)
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        bbox_to_anchor=(0.976, 0.432),
        ncol=4,
        columnspacing=1.3,
        frameon=False,
        fontsize=9,
    )
    for i, (axis, title) in enumerate(
        [
            ("slots", "Search slots"),
            ("wall_s", "Wall seconds"),
            ("sat_calls", "SAT calls"),
            ("cuda_stream_s", "CUDA stream seconds"),
        ]
    ):
        ax = fig.add_axes([0.078 + 0.231 * i, 0.154, 0.193, 0.216])
        pts = curves[axis]
        cap = pts[-1]["cap"]
        for a, c, ls in zip(ARMS, COLORS, STYLES):
            ax.plot(
                [p["cap"] for p in pts],
                [p["outcomes"][a]["filtered"] for p in pts],
                color=c,
                ls=ls,
                lw=2.0,
            )
        ax.set_xlim(0, cap)
        ax.set_ylim(0, 310)
        ax.set_yticks([0, 100, 200, 300])
        if i:
            ax.set_yticklabels([])
        ax.set_xticks([0, cap / 2, cap], ["0", f"{cap / 2:,.0f}", f"{cap:,.0f}"])
        ax.xaxis.set_major_formatter(mt.StrMethodFormatter("{x:,.0f}"))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.65)
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel(title, labelpad=6, fontweight="bold")
    fig.text(
        0.055,
        0.058,
        "Each curve stops at the smallest final budget across the 12 fresh runs. Search costs exclude training and independent audit.",
        color=MID,
    )
    fig.text(
        0.055,
        0.032,
        "Filtered pairs passed native replay, the cardinality gate and the Z3 artifact filter. Multiple pairs can express the same law.",
        color=MID,
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "comparison.png", dpi=145)
    fig.savefig(
        out / "comparison.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    generate(cli.parse_args().output)
