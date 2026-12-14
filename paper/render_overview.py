#!/usr/bin/env python3
"""Render a clean vector overview diagram of the three-stage ACGN-4B pipeline."""
import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, x, y, w, h, title, body, *, fc, ec, title_color="#111827", body_color="#1f2937",
            title_size=9.4, body_size=8.3, lw=1.15, radius=0.014):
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
        (c1_x, c1_w, "1   ORIGINAL SYMBOLIC SEARCH", "#1e3a5f", "#e8f0f8"),
        (c2_x, c2_w, "2   SEARCH ON MISSED INPUTS", "#7c2d12", "#fef3e8"),
        (c3_x, c3_w, "3   VERIFICATION AND NOVELTY", "#14532d", "#eaf6ee"),
    ]
    for x, w, text, fg, bg in headers:
        pill = FancyBboxPatch(
            (x, 0.885), w, 0.092,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=bg, edgecolor=fg, linewidth=0.95, zorder=2,
        )
        ax.add_patch(pill)
        ax.text(x + w / 2, 0.931, text, ha="center", va="center", fontsize=8.8,
                fontweight="bold", color=fg, family="DejaVu Sans", zorder=3)

    top_y, top_h = 0.505, 0.335
    bot_y, bot_h = 0.035, 0.335

    # Stage 1 boxes
    add_box(
        ax, c1_x, top_y, c1_w, top_h,
        "649 held-out Alloy predicates",
        "303 human and 346 synthetic inputs\n"
        "Multi-hop mutation without replacement\n"
        "32 slots per input",
        fc="#f8fafc", ec="#3b6ea5",
    )
    add_box(
        ax, c1_x, bot_y, c1_w, bot_h,
        "Full one-step menu",
        "Remove length limits on missed inputs\n"
        "v3.6 reaches 243 inputs in total\n"
        "v3.7 reaches 240 inputs in total",
        fc="#eff6ff", ec="#3b6ea5",
    )
    add_arrow(ax, c1_x + c1_w / 2, top_y - 0.006, c1_x + c1_w / 2, bot_y + bot_h + 0.008, color="#3b6ea5")
    ax.text(c1_x + c1_w / 2 + 0.010, (top_y + bot_y + bot_h) / 2, "remaining\ninputs",
            ha="left", va="center", fontsize=6.5, fontweight="bold", color="#1e3a5f", family="DejaVu Sans")

    # Stage 2 boxes
    add_box(
        ax, c2_x, top_y, c2_w, top_h,
        "Local Qwen3.5-4B",
        "5,192 draws per policy and seed\n"
        "BM25 examples and verified pivots\n"
        "Single adapter or alternating adapters",
        fc="#fffaf5", ec="#c2591a",
    )
    add_box(
        ax, c2_x, bot_y, c2_w, bot_h,
        "Multi-hop mutation",
        "15,576 slots per policy and seed\n"
        "One shared frontier per input\n"
        "Exclude previously attempted keys",
        fc="#fef3e8", ec="#c2591a",
    )
    # Clean gutter connection from Stage 1 bottom to Stage 2 top
    gx = (c1_x + c1_w + c2_x) / 2
    y_from = bot_y + bot_h / 2
    y_to = top_y + top_h / 2
    ax.plot([c1_x + c1_w + 0.004, gx, gx], [y_from, y_from, y_to], color="#9a3412", lw=1.35, zorder=4)
    add_arrow(ax, gx, y_to, c2_x - 0.005, y_to, color="#9a3412")
    ax.text(
        gx, (top_y + bot_y + bot_h) / 2, "406 in v3.6\n409 in v3.7", ha="center", va="center", fontsize=6.8,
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
        "Verify against the original",
        "Parse, type-check and normalize\n"
        "Exclude teachers and CanDis matches\n"
        "SAT4J scopes 3–5 and Rewarder",
        fc="#f6fbf8", ec="#2b7a4b",
    )
    add_box(
        ax, c3_x, bot_y, c3_w, bot_h,
        "Audit surviving rewrites",
        "Stress-test explicit cardinalities\n"
        "Analyze laws with Z3 and Lean\n"
        "Compare expanded symbolic support",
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
