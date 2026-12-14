#!/usr/bin/env python3
"""Render the residual-search comparisons from independently reconciled frozen ledgers."""
import argparse
import json
from pathlib import Path

POLICIES = (
    ("residual-rloo-discoveries", "RLOO, discoveries blocked"),
    ("residual-rloo-all", "RLOO, all samples blocked"),
    ("residual-escape-all", "Escape RLOO, all samples blocked"),
)


def markdown_table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join(
        [line(headers), line(["---", *["---:"] * (len(headers) - 1)]), *map(line, rows)]
    )


def render(comparison, cardinality, tex, markdown):
    if comparison["proof"]["proof_sha256"] != cardinality["discovery_proof_sha256"]:
        raise ValueError("Mismatched proof and stress receipts")
    metrics, archive, costs, subgroup, prefixes = [], [], [], [], []
    stressed = []
    for name, label in POLICIES:
        arm = comparison["arms"][name]
        neural = arm["repeats"]["all"]
        rest = arm["residual"]["all"]
        full = arm["full_root_sensitivity"]
        typed = neural["model_typed"]
        repeats = neural["typed_normalized_repeats"]
        exact = neural["exact_neural_body_repeats"]
        if neural["model_draws"] != 5192 or rest["inputs"] != 441:
            raise ValueError("Incomplete residual arm")
        percent = f"{100 * repeats / typed:.1f}"
        after = full["on_still_empty"]["all"]
        metrics.append(
            [
                label,
                exact,
                f"{percent}\\%",
                rest["discoveries"],
                rest["hit_inputs"],
                after["hit_inputs"],
                full["on_still_empty"]["alloy4fun"]["hit_inputs"],
            ]
        )
        archive.append(
            [
                label,
                f"{typed:,}",
                f"{exact:,}",
                f"{repeats:,}/{typed:,} ({percent}%)",
                rest["discoveries"],
                rest["hit_inputs"],
                rest["off_menu_neural"],
            ]
        )
        cells = [
            arm["slot_prefixes"][str(cap)]["outcome"]["all"] for cap in (1, 4, 8, 16, 32, 44, 48)
        ]
        prefixes.append([label, *(f'{c["discoveries"]} / {c["hit_inputs"]}' for c in cells)])
        stress = cardinality["arms"][name]
        retained = stress["after_removing_observed_counterexamples"]["all"]
        retained_strong = stress["on_406_after_removing_observed_counterexamples"]["all"]
        stressed.append(
            [
                label,
                rest["discoveries"] - stress["outside_selection"],
                stress["counterexamples"],
                f'{retained["rewrites"]} / {retained["inputs"]}',
                f'{retained_strong["rewrites"]} / {retained_strong["inputs"]}',
            ]
        )
        subgroup.append(
            [
                label,
                full["neural_draws_on_still_empty"],
                after["discoveries"],
                after["hit_inputs"],
                full["on_still_empty"]["alloy4fun"]["hit_inputs"],
            ]
        )
        end = arm["combined_costs"]
        costs.append(
            [
                label,
                end["discoveries"],
                end["inputs_hit"],
                f'{end["wall_s"]:.1f}',
                f'{end["sat_calls"]:,}',
                f'{end["gpu_s"]:.1f}',
                f'{arm["costs"]["reserved_gpu_seconds"]:.1f}',
            ]
        )
    if tex:
        lines = [
            r"\begin{table*}[t]\centering\small",
            r"\caption{Each continuation receives 5,192 model draws on the 441 inputs missed by the registered "
            r"CPU policy. A typed repeat has a previously evaluated normalized key. The final two columns count "
            r"inputs without a verified rewrite in the full one-step menu.}",
            r"\label{tab:escape-residual}",
            r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
            r"Continuation & Exact repeats & Typed repeat rate & New rewrites & Hit / 441 & Hit / 406 "
            r"& Human hit / 216 \\ \midrule",
            *[" & ".join(map(str, row)) + r" \\" for row in metrics],
            r"\bottomrule\end{tabular}\end{table*}",
        ]
        tex.write_text("\n".join(lines) + "\n")
    if markdown:
        sections = [
            "# CPU-first search on frozen CanDis v3.6",
            "The CPU screen found 1,065 registered rewrites on 208 of 649 inputs. Each continuation spent "
            "5,192 neural draws and 15,576 mutation slots on the 441 inputs it missed. A typed repeat is a neural "
            "proposal whose normalized key appeared in any earlier evaluated proposal on that input, including "
            "its CPU history. The off-menu neural column counts only credited model draws outside the entire "
            "original one-step generator.",
            markdown_table(
                [
                    "Continuation",
                    "Typed neural draws",
                    "Exact neural repeats",
                    "Typed repeats",
                    "Residual rewrites",
                    "Inputs reached / 441",
                    "Off-menu neural rewrites",
                ],
                archive,
            ),
            "## Discoveries and inputs reached by continuation slot",
            "Each cell gives distinct rewrites / inputs reached out of the 441 eligible predicates. The cap counts "
            "both neural and mutation slots, starting after each input's 32 CPU slots. At cap 48, 341 inputs "
            "received 48 slots and 100 had already finished after 44.",
            markdown_table(
                ["Continuation", "@1", "@4", "@8", "@16", "@32", "@44", "@48 cap"], prefixes
            ),
            "## After checking the unrestricted one-step menu",
            f'A separate {comparison["full_root_sensitivity"]["costs"]["through_native_ledger_wall_s"]:.2f}-second '
            "CPU pass found 35 more rewrites on 35 inputs. The subgroup below contains "
            "the remaining 406 inputs, including 216 human predicates. Each arm used the displayed share of "
            "its registered draws on them.",
            markdown_table(
                [
                    "Continuation",
                    "Model draws on 406",
                    "Rewrites on 406",
                    "Hit / 406",
                    "Human hit / 216",
                ],
                subgroup,
            ),
            "## Larger-scope cardinality checks",
            "Every residual discovery with an explicit cardinality operator in its source or candidate was "
            "checked under the original declarations at scope/bitwidth 8/3, 8/4 and 16/4. The last two "
            "columns give rewrites / inputs reached after removing every demonstrated counterexample. "
            "Discoveries outside the selected fragment retain their registered scope-3/4/5 evidence.",
            markdown_table(
                [
                    "Continuation",
                    "Selected on 441",
                    "Refuted",
                    "Retained on 441",
                    "Retained on 406",
                ],
                stressed,
            ),
            "## End-to-end costs",
            "Each row includes the common 20,768-slot CPU screen and its own 20,768 continuation slots. CUDA "
            "stream time measures model operations. Reserved GPU time also includes solver and CPU waits. "
            "The separate full-menu sensitivity and independent proof replay are outside these online costs.",
            markdown_table(
                [
                    "Continuation",
                    "Total rewrites",
                    "Hit / 649",
                    "Wall seconds",
                    "SAT4J calls",
                    "CUDA stream seconds",
                    "Reserved GPU seconds",
                ],
                costs,
            ),
            "[Matched cost curves](residual-costs.pdf) · [Common resource caps](resource-curves.json) · "
            "[Per-origin counts, prefixes and paired intervals](search-comparison.json) · "
            "[Cardinality stress results](cardinality-summary.json) · [Reproduction](../../../docs/escape-search.md)",
        ]
        markdown.write_text("\n\n".join(sections) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("comparison", type=Path)
    cli.add_argument("cardinality", type=Path)
    cli.add_argument("--tex", type=Path)
    cli.add_argument("--markdown", type=Path)
    args = cli.parse_args()
    render(
        json.loads(args.comparison.read_bytes()),
        json.loads(args.cardinality.read_bytes()),
        args.tex,
        args.markdown,
    )
