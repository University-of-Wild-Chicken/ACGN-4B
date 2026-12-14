#!/usr/bin/env python3
"""Compare verified input coverage and strict rewrite yield from the frozen ledgers."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from check_overlap import ROOT, coverage, rows

INK, MUTED, RULE = "#19293d", "#405369", "#b4c3d4"
MODEL, MUTATION = "#205c95", "#efc18f"
WIDTH, HEIGHT = 504, 153


def load(name, digest):
    data = (ROOT / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed evidence for {name}")
    return json.loads(data)


def read_results():
    cpu = load("full-menu-multiseed/cpu-audit/summary.json",
               "3f3e09c73d2545e22054bbc93613c29be24dc090caeb102bf6c66a5b0266af69")
    plan = load("sft-mix/design.json",
                "1f653c4e2cf33edc29e0b5b6e5be15ba11d3ee2ffb22510c54df0030b09c56e2")
    study = load("sft-mix/comparison/summary.json",
                 "ad22485839402857e22ce65a725b9cfcbd15d428a44e9147ed1ffe1f3ffec72f")
    reached = cpu["after_excluding_inconclusive"]["all"]["hit_inputs"]
    hits = [r for r in rows("sft-mix/comparison/novelty") if r["surviving"]]
    hybrid, human_hybrid = coverage(hits)
    symbolic, human_symbolic = coverage(
        r for r in rows("expanded-control/pairs")
        if r["pooled_stress"] in {"outside_selection", "passed_all_stress_bounds"}
    )
    if not (hybrid <= symbolic and len(symbolic) == study["symbolic_inputs"]
            and human_symbolic == study["symbolic_humans"]
            and {r["label"] for r in hits} == set(study["runs"])):
        raise ValueError("Inconsistent input coverage")
    mixture = [study["runs"][f"{seed}/sft-mix"] for seed in study["seeds"]]
    direct, descendants, strict = (
        mean(row[metric]["pairs"] for row in mixture)
        for metric in ("strict_direct_outside", "strict_descendant_outside", "strict_outside")
    )
    if direct + descendants != strict or len(mixture) != 3 or len(study["runs"]) != 9:
        raise ValueError("Changed search design or strict counts")
    return (reached, plan, study["inventory"]["attempted"], len(symbolic), human_symbolic,
            len(hybrid), human_hybrid, direct, descendants)


def render(output):
    (reached, plan, attempts, symbolic, human_symbolic, hybrid, human_hybrid,
     direct, descendants) = read_results()
    misses = plan["residual_predicates"]
    human = plan["human_residual_predicates"]
    draws = plan["draws_per_seed_arm"]
    slots = plan["mutation_slots_per_seed_arm"]
    strict = direct + descendants

    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.axis("off")

    def label(x, y, value, size=8, *, color=INK, bold=False, align="left"):
        ax.text(x, y, str(value), ha=align, va="center", fontsize=size, color=color,
                fontweight="bold" if bold else "normal")

    def line(x, y, u, v, color=RULE):
        ax.plot([x, u], [y, v], color=color, linewidth=0.65)

    # The CPU screen partitions the cohort before either search procedure runs.
    label(3, 16, f"CPU search on {reached + misses} predicates", 9.25, bold=True)
    line(169, 16, 183, 16, MUTED)
    line(183, 8, 183, 24, MUTED)
    for y in (8, 24):
        ax.annotate("", (197, y), (182, y),
                    arrowprops={"arrowstyle": "-|>", "lw": 0.85, "color": MUTED})
    label(202, 8, f"{reached} with a verified rewrite", 8.5, color=MUTED)
    label(202, 24, f"{misses} misses", 8.5, bold=True)
    label(268, 24, f"({human} human) shared by both searches", 8.5)
    line(3, 37, 501, 37)
    line(248, 47, 248, 148)

    label(3, 52, "(a)  How many inputs yield a rewrite?", 9.25, bold=True)
    label(160, 72, f"All ({misses})", color=MUTED, align="center")
    label(212, 72, f"Human ({human})", color=MUTED, align="center")
    line(3, 80, 237, 80)
    for y, title, detail, all_hits, people in (
        (91, "Expanded symbolic", f"One search, {attempts:,} attempts", symbolic, human_symbolic),
        (117, "Local LLM + mutation", "Union over 3 policies × 3 seeds", hybrid, human_hybrid),
    ):
        label(3, y, title, 8.5, bold=True)
        label(3, y + 10.5, detail, 7.65, color=MUTED)
        label(160, y, all_hits, 9, bold=True, align="center")
        label(212, y, people, 9, bold=True, align="center")
    label(3, 145, "The hybrid reached no additional inputs.", 8.25, bold=True)

    label(260, 52, "(b)  Where do new rewrites come from?", 9.25, bold=True)
    label(260, 71, "50/50 mixture, mean per run across three seeds", 8.0)
    label(260, 82, f"{draws:,} LLM draws + {slots:,} mutation slots per run", 8.0, color=MUTED)
    label(260, 101, f"{strict:g} strict pairs beyond symbolic support", 8.25, bold=True)
    split = 260 + 241 * direct / strict
    for start, end, n, title, fill, ink in (
        (260, split, direct, "LLM", MODEL, "white"),
        (split, 501, descendants, "Mutation", MUTATION, INK),
    ):
        ax.add_patch(Rectangle((start, 111), end - start, 20, color=fill, linewidth=0))
        label((start + end) / 2, 121, f"{n:g}", 9.25, bold=True, color=ink, align="center")
        label((start + end) / 2, 144, title, 8.25, align="center")

    fig.savefig(output, format="pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
