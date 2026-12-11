#!/usr/bin/env python3
"""Render a clean vector overview diagram of the three-stage ACGN-4B pipeline."""
import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, x, y, w, h, title, body, *, fc, ec, title_color="#111827", body_color="#1f2937",
            title_size=8.4, body_size=7.15, lw=1.15, radius=0.014):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h - 0.042, title,
        ha="center", va="top", fontsize=title_size, fontweight="bold",
        color=title_color, family="DejaVu Sans", zorder=3,
    )
    ax.text(
        x + w / 2, y + h - 0.118, body,
        ha="center", va="top", fontsize=body_size, linespacing=1.34,
        color=body_color, family="DejaVu Sans", zorder=3,
    )


def add_arrow(ax, x0, y0, x1, y1, *, color="#374151", lw=1.35, rad=0.0, ls="-"):
    arrow = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=4,
    )
    ax.add_patch(arrow)


def render(out_path: Path) -> None:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(10.2, 3.25))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Three clean column coordinates with generous gutters
    c1_x, c1_w = 0.010, 0.285
    c2_x, c2_w = 0.352, 0.296
    c3_x, c3_w = 0.700, 0.290

    # Stage headers across the top
    headers = [
        (c1_x, c1_w, "STAGE 1: CPU SYMBOLIC SWEEP (0 GPU)", "#1e3a5f", "#e8f0f8"),
        (c2_x, c2_w, "STAGE 2: RESIDUAL NEURAL-SYMBOLIC", "#7c2d12", "#fef3e8"),
        (c3_x, c3_w, "STAGE 3: VERIFY, STRESS-AUDIT & LIFT", "#14532d", "#eaf6ee"),
    ]
    for x, w, text, fg, bg in headers:
        pill = FancyBboxPatch(
            (x, 0.885), w, 0.092,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=bg, edgecolor=fg, linewidth=0.95, zorder=2,
        )
        ax.add_patch(pill)
        ax.text(x + w / 2, 0.931, text, ha="center", va="center", fontsize=7.0,
                fontweight="bold", color=fg, family="DejaVu Sans", zorder=3)

    top_y, top_h = 0.505, 0.335
    bot_y, bot_h = 0.035, 0.335

    # Stage 1 boxes
    add_box(
        ax, c1_x, top_y, c1_w, top_h,
        "649 Held-Out Alloy Predicates",
        "303 human (Alloy4Fun) + 346 synthetic\n"
        "Multi-hop mutation w/o replacement (32 slots)\n"
        "1,065 rewrites on 208 inputs (107.9k SAT)",
        fc="#f8fafc", ec="#3b6ea5",
    )
    add_box(
        ax, c1_x, bot_y, c1_w, bot_h,
        "Unrestricted 1-Step Root Pass",
        "Lift 512-pos / 32-tok menu caps on misses\n"
        "+35 rewrites on 35 inputs in 29s (v3.6)\n"
        "CPU total: 1,100/1,067 pairs, 243/240 inputs",
        fc="#eff6ff", ec="#3b6ea5",
    )
    add_arrow(ax, c1_x + c1_w / 2, top_y - 0.006, c1_x + c1_w / 2, bot_y + bot_h + 0.008, color="#3b6ea5")
    ax.text(c1_x + c1_w / 2 + 0.010, (top_y + bot_y + bot_h) / 2, "441 zero-hit\ninputs (v3.6)",
            ha="left", va="center", fontsize=6.5, fontweight="bold", color="#1e3a5f", family="DejaVu Sans")

    # Stage 2 boxes
    add_box(
        ax, c2_x, top_y, c2_w, top_h,
        "Qwen3.5-4B Residual Probing",
        "5,192 probes (4-bit NF4 QLoRA, r=16)\n"
        "BM25 examples + latest verified pivot prompt\n"
        "All-sampled trie mask (repeats 59% → 37%)",
        fc="#fffaf5", ec="#c2591a",
    )
    add_box(
        ax, c2_x, bot_y, c2_w, bot_h,
        "Multi-Hop Pivot Expansion",
        "15,576 mutation slots (3 per neural probe)\n"
        "Reaches +48–59 inputs / seed (30–39 human)\n"
        "66–71 residual human hits across 3 seeds (v3.7/v3.6)",
        fc="#fef3e8", ec="#c2591a",
    )
    # Clean gutter connection from Stage 1 bottom to Stage 2 top
    gx = (c1_x + c1_w + c2_x) / 2
    y_from = bot_y + bot_h / 2
    y_to = top_y + top_h / 2
    ax.plot([c1_x + c1_w + 0.004, gx, gx], [y_from, y_from, y_to], color="#9a3412", lw=1.35, zorder=4)
    add_arrow(ax, gx, y_to, c2_x - 0.005, y_to, color="#9a3412")
    ax.text(
        gx, (top_y + bot_y + bot_h) / 2, "406/409 misses\n(216/217 human)", ha="center", va="center", fontsize=5.8,
        fontweight="bold", color="#9a3412", family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=6,
    )

    # Vertical feedback arrows between Stage 2 top & bottom
    x_left = c2_x + c2_w * 0.36
    x_right = c2_x + c2_w * 0.64
    add_arrow(ax, x_left, top_y - 0.006, x_left, bot_y + bot_h + 0.008, color="#c2591a")
    ax.text(x_left - 0.010, (top_y + bot_y + bot_h) / 2, "verified\npivots",
            ha="right", va="center", fontsize=6.6, fontweight="bold", color="#9a3412", family="DejaVu Sans")
    add_arrow(ax, x_right, bot_y + bot_h + 0.008, x_right, top_y - 0.006, color="#c2591a", ls="--")
    ax.text(x_right + 0.010, (top_y + bot_y + bot_h) / 2, "frontier\nfeedback",
            ha="left", va="center", fontsize=6.6, fontweight="bold", color="#9a3412", family="DejaVu Sans")

    # Stage 3 boxes
    add_box(
        ax, c3_x, top_y, c3_w, top_h,
        "Online Verification Gate (v3.6 / v3.7)",
        "Parse, type-check & normalize (excl. source/teachers)\n"
        "CanDis disagreement (v3.7 adds RexGen algebra)\n"
        "SAT4J scopes 3–5 + polarity witnesses + Rewarder",
        fc="#f6fbf8", ec="#2b7a4b",
    )
    add_box(
        ax, c3_x, bot_y, c3_w, bot_h,
        "Offline Stress Audit & Law Lifting",
        "Cardinality stress (8/3, 8/4, 16/4): 376/377 refuted\n"
        "Z3 FOL (666 study): 404 uncond. + 160 decl.-dep.\n"
        "Anti-unifier: 32 + 4 proved schemas; Lean 4 proofs",
        fc="#eaf6ee", ec="#2b7a4b",
    )

    # Clean gutter merge from BOTH Stage 2 boxes into Stage 3 Online Gate
    gx2 = (c2_x + c2_w + c3_x) / 2
    y_gate = top_y + top_h / 2
    ax.plot([c2_x + c2_w + 0.004, gx2], [y_gate, y_gate], color="#2b7a4b", lw=1.35, zorder=4)
    ax.plot([c2_x + c2_w + 0.004, gx2, gx2], [bot_y + bot_h / 2, bot_y + bot_h / 2, y_gate],
            color="#2b7a4b", lw=1.35, zorder=4)
    add_arrow(ax, gx2, y_gate, c3_x - 0.005, y_gate, color="#2b7a4b")
    ax.text(
        gx2, (top_y + bot_y + bot_h) / 2, "all\nproposals", ha="center", va="center", fontsize=6.2,
        fontweight="bold", color="#14532d", family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=6,
    )

    # Online Gate -> Offline Audit arrow
    add_arrow(ax, c3_x + c3_w / 2, top_y - 0.006, c3_x + c3_w / 2, bot_y + bot_h + 0.008, color="#2b7a4b")
    ax.text(c3_x + c3_w / 2 + 0.010, (top_y + bot_y + bot_h) / 2, "credited\ndiscoveries",
            ha="left", va="center", fontsize=6.7, fontweight="bold", color="#14532d", family="DejaVu Sans")

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(out_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.output)


if __name__ == "__main__":
    main()
