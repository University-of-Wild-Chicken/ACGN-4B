#!/usr/bin/env python3
"""Render the paper's paired search-seed table from the independent recount."""
import argparse
import json
from pathlib import Path

from render_escape import markdown_table


def render(study):
    with (study / "protocol.json").open() as stream:
        protocol = json.load(stream)
    with (study / "statistics.json").open() as stream:
        stats = json.load(stream)
    seeds = protocol["independent_search_seeds"]
    if {str(n) for n in seeds} != set(stats["seeds"]) or protocol[
        "historical_seed"
    ] in seeds:
        raise ValueError("The table requires the three precommitted fresh seed pairs")
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{Both all-sampled arms on three fresh search seeds. Each arm spends 5,192 neural draws on the same 406 CPU misses. Rewrites and human inputs reached (of 216) are counted after the cardinality checks.}",
        r"\label{tab:multiseed}",
        r"\begin{tabular}{@{}r rrr rrr@{}}\toprule",
        r" & \multicolumn{3}{c}{Surviving rewrites} & \multicolumn{3}{c}{Human inputs reached} \\",
        r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
        r"Seed & RLOO & Escape & $\Delta$ & RLOO & Escape & $\Delta$ \\ \midrule",
    ]
    for seed in seeds:
        row = stats["seeds"][str(seed)]
        values = [str(seed)]
        for key in ("rewrites", "human_hits"):
            control = row["rloo-all"][key]
            escape = row["escape-all"][key]
            delta = row["difference"][key]
            if escape - control != delta:
                raise ValueError(f"Unreconciled {key} difference at seed {seed}")
            values.extend(
                [str(control), str(escape), f"${delta:+d}$" if delta else "0"]
            )
        lines.append(" & ".join(values) + r" \\")
    lines.append(r"\midrule")
    means = ["Mean"]
    for key in ("rewrites", "human_hits"):
        summary = stats["fresh_only"][key]
        means.extend(
            [
                f'{summary["mean_rloo"]:.1f}',
                f'{summary["mean_escape"]:.1f}',
                f'${summary["mean_difference"]:+.1f}$',
            ]
        )
    lines.extend(
        [" & ".join(means) + r" \\", r"\bottomrule\end{tabular}", r"\end{table}"]
    )
    return "\n".join(lines) + "\n"


def render_markdown(study):
    def read(name):
        return json.loads((study / name).read_text())

    stats = read("statistics.json")
    audit = read("audit/summary.json")
    prefixes = read("prefixes.json")["means"]
    primary, budgets = [], []
    arms = ("rloo-all", "escape-all")
    for seed, outcomes in sorted(stats["seeds"].items()):
        row = [seed]
        for key in ("rewrites", "human_hits"):
            row += [outcomes[arm][key] for arm in arms]
            row += [f'{outcomes["difference"][key]:+d}']
        primary.append(row)
        for arm, label in zip(arms, ("RLOO", "Escape")):
            outcome = outcomes[arm]
            search = audit["arms"][f"{seed}/{arm}"]["search"]["all"]
            measured = read(f"seed-{seed}/{arm}/summary.json")
            budgets.append(
                [
                    seed,
                    label,
                    outcome["raw_pairs"],
                    outcome["raw_pairs"] - outcome["rewrites"],
                    outcome["model_first"],
                    outcome["mutation_first"],
                    f'{search["typed_neural_repeat_rate"]:.1%}',
                    f'{measured["sat_calls"]:,}',
                    round(measured["inclusive_gpu_s"]),
                    f'{measured["inclusive_elapsed_wall_s"]/60:.1f}',
                ]
            )
    means = ["Mean"]
    summary = []
    for key, label in (
        ("rewrites", "Surviving rewrites"),
        ("human_hits", "Human inputs reached"),
    ):
        metric = stats["fresh_only"][key]
        means.extend(
            [
                f'{metric["mean_rloo"]:.1f}',
                f'{metric["mean_escape"]:.1f}',
                f'{metric["mean_difference"]:+.1f}',
            ]
        )
        lo, hi = metric["interval95"]
        summary.append(
            [
                label,
                f'{metric["mean_difference"]:+.1f}',
                f'{metric["min_difference"]:+d} to {metric["max_difference"]:+d}',
                f'{metric["wins"]} / {metric["ties"]} / {metric["losses"]}',
                f"{lo:+.1f} to {hi:+.1f}",
            ]
        )
    old = stats["previously_observed"]
    historical = (
        f'The previously observed seed {old["search_seed"]} yielded {old["rloo-all"]["rewrites"]} versus {old["escape-all"]["rewrites"]} rewrites and reached '
        f'{old["rloo-all"]["human_hits"]} versus {old["escape-all"]["human_hits"]} human inputs in standard and escape RLOO, respectively. It is excluded from the fresh-seed means.'
    )
    distribution = []
    for arm, label in zip(arms, ("RLOO", "Escape")):
        distribution.append(
            [
                label,
                *(
                    sum(len(r[arm]) >= n for r in stats["human_subjects_reached"])
                    for n in (1, 2, 3)
                ),
            ]
        )
    prefix_rows = []
    for arm, label in zip(arms, ("RLOO", "Escape")):
        cells = [prefixes[arm][str(k)] for k in (1, 4, 8, 16, 32, 52)]
        prefix_rows.append(
            [label, *(f'{c["rewrites"]:.1f} / {c["human_inputs"]:.1f}' for c in cells)]
        )
    return (
        "\n\n".join(
            [
                "# Full-menu residual search across three fresh seeds",
                "Both all-sampled Qwen3.5-4B adapters received 5,192 neural draws and 15,576 mutation slots per seed on the same 406 predicates left by the CPU screen. Human coverage counts the 216 residual Alloy4Fun inputs with at least one surviving rewrite.",
                markdown_table(
                    [
                        "Fresh seed",
                        "RLOO rewrites",
                        "Escape rewrites",
                        "Difference",
                        "RLOO human inputs",
                        "Escape human inputs",
                        "Difference",
                    ],
                    primary + [means],
                ),
                historical,
                "## How consistent was the difference?",
                markdown_table(
                    [
                        "Outcome",
                        "Mean difference",
                        "Observed seed range",
                        "Escape wins / ties / losses",
                        "95% parent interval",
                    ],
                    summary,
                ),
                "Differences are escape minus standard RLOO. The intervals use 10,000 paired bootstrap samples of parents, holding the three search seeds and trained checkpoints fixed. The three seed differences show variation across search trajectories. All generated relatives stay with their parent. [Prespecified statistics](statistical-plan.md) · [Independent counts and intervals](statistics.json) · [Statistical report](statistical-results.md)",
                markdown_table(
                    [
                        "Arm",
                        "Human inputs hit in at least one seed",
                        "In at least two seeds",
                        "In all three seeds",
                    ],
                    distribution,
                ),
                "## Verification, repeats and search cost",
                markdown_table(
                    [
                        "Seed",
                        "Arm",
                        "Scope 3–5 pairs",
                        "Refuted",
                        "Surviving direct",
                        "Surviving mutation",
                        "Typed neural repeat rate",
                        "Continuation SAT calls",
                        "CUDA-stream seconds",
                        "Wall minutes",
                    ],
                    budgets,
                ),
                "Every credited spelling was replayed under the original declarations. A cardinality operator at either resolved endpoint triggers all three extra scope/bitwidth checks (8/3, 8/4, 16/4). Any witnessed counterexample removes the corresponding normalized pair in every fresh run. Cost covers the timed continuation. The frozen CPU handoff is shared. [Native checks, sensitivity and countermodels](audit/summary.json)",
                f'The larger-scope checks refuted {audit["stress_surfaces"]["counterexample"]} exact input–spelling pairs and cleared {audit["stress_surfaces"]["passed_all_stress_bounds"]} at all three bounds. The refutations removed {audit["fresh_pair_stress"]["counterexample"]} distinct normalized rewrites across the fresh arms. The remaining {audit["stress_surfaces"]["outside_selection"]:,} input–spelling pairs had no explicit cardinality operator and retain their scope 3–5 evidence.',
                "## Discovery prefixes",
                "Each cell gives mean surviving rewrites / mean human inputs reached across fresh seeds by the indicated continuation slot per input. The full allocation is 48 or 52 slots per input. [Exact per-seed counts](prefixes.json)",
                markdown_table(
                    ["Arm", "@1", "@4", "@8", "@16", "@32", "Full"], prefix_rows
                ),
                "[Frozen protocols and prior result](README.md) · [Reproduction commands](../../../docs/full-menu-multiseed-run.md)",
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.study))
    if args.markdown:
        args.markdown.write_text(render_markdown(args.study))
