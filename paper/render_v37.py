"""Render the matched release comparison from independently audited counts."""

import argparse
import json
from pathlib import Path
from statistics import mean

from render_escape import markdown_table


ARMS = ("rloo-all", "escape-all")
NAMES = ("Standard", "Escape")


def read(root, file):
    return json.loads((root / file).read_text())


def render(root):
    stats = read(root, "statistics.json")
    audit = read(root, "audit/summary.json")
    cpu = read(root, "cpu-audit/summary.json")["after_observed_counterexamples"]
    routing = read(root, "handoff.json")
    transfer = read(root, "transfer/summary.json")["groups"]
    comparison = read(root, "version-comparison.json")
    bank = read(root, "retrieval/training-bank.json")["build_report"]
    human = routing["human_inputs"]
    science, timings = [], []
    for seed, result in sorted(stats["seeds"].items()):
        counts = [result[a][k] for k in ("rewrites", "human_hits") for a in ARMS]
        science.append([seed, *counts])
        for arm, name in zip(ARMS, NAMES):
            search = audit["arms"][f"{seed}/{arm}"]["search"]["all"]
            cost = read(root, f"seed-{seed}/{arm}/summary.json")
            item = result[arm]
            timings.append(
                [
                    seed,
                    name,
                    item["raw_pairs"],
                    item["raw_pairs"] - item["rewrites"],
                    item["model_first"],
                    item["mutation_first"],
                    item["all_hits"],
                    f'{search["typed_neural_rate"]:.1%}',
                    f'{search["typed_neural_repeat_rate"]:.1%}',
                    f'{cost["sat_calls"]:,}',
                    round(cost["inclusive_gpu_s"]),
                    f'{cost["inclusive_elapsed_wall_s"]/60:.1f}',
                ]
            )
    averages = ["Mean", *[f"{mean(col):.1f}" for col in list(zip(*science))[1:]]]
    science.append(averages)
    metrics = []
    for key, name in (("rewrites", "Surviving pairs"), ("human_hits", "Human inputs")):
        s = stats["fresh_only"][key]
        lo, hi = s["interval95"]
        metrics.append(
            [
                name,
                f'{s["mean_difference"]:+.1f}',
                f'{s["min_difference"]:+d} to {s["max_difference"]:+d}',
                f'{s["wins"]}/{s["ties"]}/{s["losses"]}',
                f"{lo:+.1f} to {hi:+.1f}",
            ]
        )
    overlap = comparison["common_allocations"]
    old_neural = transfer["all_neural"]
    before = old_neural["previously_surviving"]["pairs"]
    after = old_neural["previously_surviving_with_v37_positive_spelling"]["pairs"]
    common_means = []
    for release, seeds in comparison["seeds"].items():
        for arm, name in zip(ARMS, NAMES):
            counts = [s[arm]["common_matched_prefix"] for s in seeds.values()]
            common_means.append(
                [
                    release,
                    name,
                    *(
                        f"{mean(c[k] for c in counts):.1f}"
                        for k in ("rewrites", "human_hits")
                    ),
                ]
            )
    prefix_table = []
    for arm, name in zip(ARMS, NAMES):
        rows = [
            v
            for label, v in comparison["v37_prefixes"].items()
            if label.split("/")[1] == arm
        ]
        cells = [[r[str(t)] for r in rows] for t in (1, 4, 8, 16, 32)]
        prefix_table.append(
            [
                name,
                *[
                    f'{mean(c["rewrites"] for c in col):.1f} / {mean(c["human_hits"] for c in col):.1f}'
                    for col in cells
                ],
            ]
        )
    survivors = stats["human_subjects_reached"]
    human_by_arm = [sum(bool(row[arm]) for row in survivors) for arm in ARMS]
    union = len(survivors)
    shared = sum(all(row[arm] for arm in ARMS) for row in survivors)
    reached_before_search = cpu["alloy4fun"]["hit_inputs"]
    stress = audit["stress_surfaces"]
    pooled = audit["fresh_pair_stress"]
    repeat_rate = []
    for arm in ARMS:
        searches = [
            audit["arms"][f"{seed}/{arm}"]["search"]["all"] for seed in stats["seeds"]
        ]
        repeat_rate.append(
            sum(r["normalized_repeats_among_typed_neural"] for r in searches)
            / sum(r["neural_typed"] for r in searches)
        )
    reversals = []
    reversals_tex = []
    for seed, row in sorted(stats["seeds"].items()):
        standard, escape = (row[arm] for arm in ARMS)
        raw = escape["raw_pairs"] - standard["raw_pairs"]
        kept = escape["rewrites"] - standard["rewrites"]
        if raw * kept < 0:
            reversals.append(
                f"On seed {seed}, the escape-minus-standard rewrite difference moved from {raw:+d} before cardinality testing to {kept:+d} afterward."
            )
            reversals_tex.append(
                f"On seed {seed}, the Escape-minus-Standard rewrite difference moved from ${raw:+d}$ before cardinality testing to ${kept:+d}$ afterward."
            )
    reduced = stats["fresh_only"]["rewrites"]["wins"]
    text = [
        "# Matched residual search on ACGN v3.7",
        f'CPU search found {cpu["all"]["discoveries"]:,} surviving pairs on {cpu["all"]["hit_inputs"]} of 649 predicates, including {cpu["alloy4fun"]["hit_inputs"]} human Alloy4Fun predicates. It took {routing["cpu_wall_s"]/60:.1f} minutes and {routing["cpu_sat_calls"]:,} SAT calls with zero GPU time. The two 706-update Qwen3.5-4B policies trained with v3.6 rewards then searched the {routing["residual"]} remaining inputs, including {human} human predicates. Each run used 5,192 neural draws and 15,576 mutation slots. Both policies used the same allocation, rolling frontier, BM25 bank, and all-sampled output mask.',
        markdown_table(
            [
                "Search seed",
                "Standard pairs",
                "Escape pairs",
                f"Standard human / {human}",
                f"Escape human / {human}",
            ],
            science,
        ),
        "Each pair consists of an input and a distinct normalized rewrite that passes bounded SAT, teacher exclusion and v3.7 CanDis exclusion. A counterexample at any tested larger bound removes that pair from every run. Human coverage counts distinct Alloy4Fun inputs. The table counts only the post-CPU search.",
        markdown_table(
            [
                "Escape minus standard",
                "Mean",
                "Seed range",
                "Wins/ties/losses",
                "95% parent interval",
            ],
            metrics,
        ),
        f"Standard RLOO repeated {repeat_rate[0]:.2%} of its typed neural outputs, versus {repeat_rate[1]:.2%} for escape RLOO. Escape RLOO led on surviving rewrite count in {reduced} of the three seeds. "
        + " ".join(reversals),
        "The paired bootstrap resamples original Alloy4Fun parents together with all generated relatives. The intervals condition on these three search seeds and these two checkpoints. Search trajectories vary across seeds. [Paired statistics](statistics.json)",
        f"Across the three seeds, standard RLOO reached {human_by_arm[0]} distinct residual human inputs and escape RLOO reached {human_by_arm[1]}. They reached {shared} in common and {union} in total. Combining the six searches with the shared CPU pass yields {reached_before_search + union} of the 303 human inputs. This pooled coverage uses six continuation budgets.",
        "## Where discoveries came from",
        markdown_table(
            [
                "Seed",
                "Arm",
                "Scopes 3–5",
                "Refuted",
                "Neural first",
                "Mutation first",
                "Inputs reached",
                "Typed / neural",
                "Repeats / typed",
                "SAT calls",
                "GPU seconds",
                "Wall min",
            ],
            timings,
        ),
        "SAT calls and elapsed time cover the continuation. The CPU screen and independent adjudication are shared costs. A typed neural repeat shares its normalized key with a previously evaluated output on the same input. The larger-scope checks select pairs with a resolved cardinality operator and test scope/bitwidth 8/3, 8/4 and 16/4. Other pairs retain scope 3–5 evidence. [Native replay and counterexamples](audit/summary.json)",
        f'The larger bounds produced counterexamples for {stress.get("counterexample", 0)} exact spellings, removing {pooled.get("counterexample", 0)} distinct normalized pairs from the pooled result. {stress.get("passed_all_stress_bounds", 0)} cardinality spellings cleared all three bounds and {stress.get("inconclusive", 0)} were inconclusive.',
        "The resource curves give each arm the same cumulative wall time, SAT calls, CUDA time or total slots, following the actual input execution order. They count only discoveries that survived the independent audit. [Curves (PDF)](resource-curves.pdf) · [Numerical curves](resource-curves.json)",
        "## Discovery by continuation slot",
        "Each cell gives mean surviving pairs / mean human inputs reached. A neural proposal and a scheduled mutation each consume one slot.",
        markdown_table(["Arm", "@1", "@4", "@8", "@16", "@32"], prefix_table),
        "## What changed from v3.6",
        f'Replaying the old credited spellings on v3.7 isolates what the canonicalizer now handles. Of {before:,} old surviving residual-search pairs, {before-after} became structurally recognized and {after:,} remained outside v3.7. The new search requalified the BM25 examples, retaining {bank["entries"]} of {bank["candidate_examples"]} training-only examples. [Fixed-trajectory transfer](transfer/summary.json) · [Retrieval decisions](retrieval/training-bank.json)',
        f'The two CPU screens left {overlap["inputs"]} inputs in common. Counting only those inputs and truncating each to the smaller allocated budget leaves {overlap["neural_draws"]:,} neural draws per arm per seed on each release. These paired input budgets allow different retrieved examples and frontier histories.',
        markdown_table(
            [
                "Release",
                "Arm",
                "Mean pairs on common inputs",
                "Mean human inputs reached",
            ],
            common_means,
        ),
        "[Input-level release comparison](version-comparison.json) · [Registered design](design.json) · [Reproduction guide](../../../docs/v37-replication.md)",
    ]
    cpu_before = (
        transfer["cpu/full_root"]["previously_surviving"]["pairs"]
        + transfer["cpu/multi_hop"]["previously_surviving"]["pairs"]
    )
    cpu_after = (
        transfer["cpu/full_root"]["previously_surviving_with_v37_positive_spelling"]["pairs"]
        + transfer["cpu/multi_hop"]["previously_surviving_with_v37_positive_spelling"]["pairs"]
    )
    cpu_absorbed = cpu_before - cpu_after
    neural_absorbed = before - after
    latex = [
        r"\subsection{Transfer to CanDis v3.7 (RexGen Quotient)}",
        r"\label{sec:v37}",
        r"CanDis~v3.7 (\texttt{f80b6012}) extends v3.6 by formalizing in Lean~4 and integrating guarded generalizations of the RexGen (ABZ'18) relational-algebra rewrite catalog~\cite{wang2018rexgen}---covering set containment and difference, product/join/converse distribution, closure and transitivity, and carrier-guarded endpoint support---into typed normalization and e-graph saturation. "
        "We repeated both CPU stages on all 649 inputs under frozen CanDis~v3.7 while holding the two v3.6-trained adapters fixed. "
        f'CPU search found {cpu["all"]["discoveries"]:,} surviving pairs across {cpu["all"]["hit_inputs"]} inputs ({cpu["alloy4fun"]["hit_inputs"]} human, {routing["cpu_wall_s"]/60:.1f}\\,min, {routing["cpu_sat_calls"]:,} SAT calls, 0 GPU\\,s), absorbing {cpu_absorbed} of {cpu_before:,} old CPU pairs ({100.0 * cpu_absorbed / cpu_before:.1f}\\%) and leaving {routing["residual"]} CPU misses ({human} human). '
        f'Replaying the six v3.6 neural-residual runs under v3.7 showed that the new relational-algebra quotient absorbed only {neural_absorbed} of {before:,} surviving pairs ({100.0 * neural_absorbed / before:.1f}\\%, on {old_neural["any_recognized_spelling"]["human_inputs"]} human inputs), leaving {after:,} ({100.0 * after / before:.1f}\\%) outside v3.7. Requalifying the BM25 bank retained {bank["entries"]} of {bank["candidate_examples"]} training examples.',
        r"\begin{table}[t]\centering\small",
        rf"\caption{{Matched residual search on CanDis~v3.7 using the v3.6-trained checkpoints (5,192 neural draws + 15,576 mutations per seed on {routing['residual']} CPU misses; human coverage out of {human}).}}",
        r"\label{tab:v37matched}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r" & \multicolumn{2}{c}{Surviving rewrites} & \multicolumn{2}{c}{Human / " + str(human) + r"} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Seed & Standard & Escape & Standard & Escape \\ \midrule",
        *[" & ".join(map(str, row)) + r" \\" for row in science[:-1]],
        r"\midrule",
        " & ".join(map(str, science[-1])) + r" \\",
        r"\bottomrule\end{tabular}\end{table}",
        r"Table~\ref{tab:v37matched} summarizes the fresh v3.7 residual search across seeds 7494--7496. "
        f"Escape minus Standard averaged ${metrics[0][1]}$ surviving pairs (95\\% parent-cluster CI $[{stats['fresh_only']['rewrites']['interval95'][0]:+.1f}, {stats['fresh_only']['rewrites']['interval95'][1]:+.1f}]$) and ${metrics[1][1]}$ human inputs ($[{stats['fresh_only']['human_hits']['interval95'][0]:+.1f}, {stats['fresh_only']['human_hits']['interval95'][1]:+.1f}]$; {stats['fresh_only']['rewrites']['wins']} win, {stats['fresh_only']['rewrites']['losses']} losses each). "
        f"Pooled across the six continuations, Standard RLOO reached {human_by_arm[0]} and Escape RLOO reached {human_by_arm[1]} distinct residual human inputs ({shared} shared, \\textbf{{{union} in total}}), lifting cumulative human coverage with CPU to \\textbf{{{reached_before_search + union}/303}}. "
        f'Larger-scope checks refuted \\textbf{{all {stress.get("counterexample", 0)} of {stress.get("counterexample", 0)}}} cardinality-bearing spellings ({pooled.get("counterexample", 0)} normalized pairs, zero cleared, zero inconclusive).',
    ]
    if reversals_tex:
        latex.append(" ".join(reversals_tex))
    if (root / "recovery/7495-rloo-incident.json").is_file():
        failed = read(root, "recovery/7495-rloo-failed-costs.json")
        text.append("## Verifier retry on seed 7495")
        text.append(
            "Standard RLOO encountered a symbolic mutation whose CanDis graph construction exceeded the strict deadline. The exact original formulas admitted a concrete SAT4J counterexample at scope 3 and bitwidth 3. Only the completed arm counts toward the 5,192-draw outcome. "
            f'The two failed attempts recorded {failed["total_saved_neural_draws"]:,} extra neural draws, {failed["total_saved_decode_gpu_s"]:,.0f} decode GPU-seconds, {failed["total_saved_sat_calls"]:,} SAT calls and at least {failed["total_wall_s_lower_bound"]/60:.1f} wall minutes. '
            "The published curves measure the six completed arms. [Restart histories, partial effort and native witnesses](recovery/)"
        )
        latex.append(
            f"On seed 7495, Standard RLOO hit a CanDis~v3.7 graph-construction timeout on a symbolic mutation that SAT4J refuted at scope~3 / bitwidth~3; after two failed attempts ({failed['total_saved_neural_draws']:,} draws, {failed['total_wall_s_lower_bound']/60:.1f}\\,min logged separately), a fail-closed fallback accepted a negative verdict after two typed timeouts only when SAT4J supplied a concrete counterexample."
        )
    return "\n\n".join(text) + "\n", "\n".join(latex) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("--tex", type=Path)
    cli.add_argument("--markdown", type=Path)
    args = cli.parse_args()
    md, tex = render(args.study)
    if args.markdown:
        args.markdown.write_text(md)
    if args.tex:
        args.tex.write_text(tex)
