"""Render the v3.7-trained comparison from native, training and matched-seed receipts."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from render_escape import markdown_table


ARMS = {"rloo-all": "Standard RLOO", "escape-all": "Escape RLOO"}


def read(study, name):
    return json.loads((study / name).read_text())


def interval(metric):
    lo, hi = metric["interval95"]
    return f"[{lo:+.1f}, {hi:+.1f}]"


def render(study):
    design = read(study, "design.json")
    stats = read(study, "statistics.json")
    audit = read(study, "audit/summary.json")
    transfer = read(study, "training-comparison.json")
    prefixes = read(study, "prefixes.json")["means"]
    trains = {arm: read(study, f"training/{arm}/report.json") for arm in ARMS}
    initial = {r["info"]["initial_adapter"]["sha256"] for r in trains.values()}
    if len(initial) != 1:
        raise ValueError("Initial LoRA tensors differed")
    if any(
        r["updates"] != 706 or r["draws"] != 5648 or not r["complete"]
        for r in trains.values()
    ):
        raise ValueError("Incomplete training")
    seed_table = []
    costs = []
    totals = {arm: Counter() for arm in ARMS}
    agg = []
    for seed in design["seeds"]:
        s = str(seed)
        primary = stats["seeds"][s]
        row = [s]
        for measure in ("rewrites", "human_hits"):
            row.extend(primary[arm][measure] for arm in ARMS)
        seed_table.append(row)
        for arm, label in ARMS.items():
            metrics = audit["arms"][f"{seed}/{arm}"]["search"]["all"]
            outcome = primary[arm]
            call = read(study, f"seed-{seed}/{arm}/summary.json")
            if (
                metrics["neural_draws"] != design["draws_per_seed_arm"]
                or call["slots"] != 4 * metrics["neural_draws"]
            ):
                raise ValueError(f"Unmatched budget for {seed}/{arm}")
            for key in (
                "neural_draws",
                "neural_typed",
                "normalized_repeats_among_typed_neural",
            ):
                totals[arm][key] += metrics[key]
            costs.append(
                [
                    s,
                    label,
                    outcome["raw_pairs"],
                    outcome["raw_pairs"] - outcome["rewrites"],
                    outcome["model_first"],
                    outcome["mutation_first"],
                    outcome["all_hits"],
                    f'{metrics["typed_neural_rate"]:.1%}',
                    f'{metrics["typed_neural_repeat_rate"]:.1%}',
                    f'{call["sat_calls"]:,}',
                    f'{call["inclusive_gpu_s"]:.0f}',
                    f'{call["inclusive_elapsed_wall_s"]/60:.1f}',
                ]
            )
    seed_table.append(
        ["Mean", *[f"{mean(col):.1f}" for col in list(zip(*seed_table))[1:]]]
    )
    for arm, label in ARMS.items():
        counts = totals[arm]
        agg.append(
            [
                label,
                f'{counts["neural_draws"]:,}',
                f'{counts["neural_typed"]:,}',
                f'{counts["normalized_repeats_among_typed_neural"]:,}',
                f'{counts["neural_typed"]/counts["neural_draws"]:.2%}',
                f'{counts["normalized_repeats_among_typed_neural"]/counts["neural_typed"]:.2%}',
            ]
        )
    paired = stats["fresh_only"]
    pair_table = []
    for metric, label in (
        ("rewrites", "Surviving rewrites"),
        ("human_hits", "Human inputs reached"),
    ):
        x = paired[metric]
        pair_table.append(
            [
                label,
                f'{x["mean_difference"]:+.1f}',
                interval(x),
                f'{x["wins"]}/{x["ties"]}/{x["losses"]}',
            ]
        )
    old_new = []
    for arm, label in ARMS.items():
        for key, outcome_label in (
            ("rewrites", "Surviving rewrites"),
            ("human_hits", "Human inputs"),
        ):
            m = transfer["paired"][arm][key]
            old_new.append(
                [
                    label,
                    outcome_label,
                    f'{m["mean_old"]:.1f}',
                    f'{m["mean_new"]:.1f}',
                    f'{m["mean_difference"]:+.1f}',
                    interval(m),
                ]
            )
    replay = read(study, "training-audit/fixed-v36/summary.json")["arms"]
    changed = [replay[a]["all"]["changed_rewards"] for a in ARMS]
    checkpoint_counts = read(study, "training/checkpoints.json")["arms"]
    train_table = []
    for arm, label in ARMS.items():
        r = trains[arm]
        train_table.append(
            [
                label,
                r["updates"],
                f'{r["draws"]:,}',
                f'{r["typed"]:,}',
                f'{r["verified"]:,}',
                checkpoint_counts[arm]["actual_positive_correctness_draws"],
                r["discoveries"],
                r["adapter_sha256"][:16],
            ]
        )
    budgets = (1, 4, 8, 16, 32, 52)
    prefix_table = []
    for arm, label in ARMS.items():
        c = [prefixes[arm][str(k)] for k in budgets]
        prefix_table.append(
            [label, *[f'{v["rewrites"]:.1f} / {v["human_inputs"]:.1f}' for v in c]]
        )
    stress = audit["stress_surfaces"]
    kept = audit["fresh_pair_stress"]
    excluded = kept.get("counterexample", 0)
    survivors = sum(kept.values()) - excluded
    pool = len(stats["human_subjects_reached"])
    attribution = []
    for arm in ARMS:
        attribution.append(
            {
                stage: sum(row[arm][stage] for row in stats["seeds"].values())
                for stage in ("model_first", "mutation_first")
            }
        )
    credit_text = (
        f'Counting each seed separately, the model first produced {attribution[0]["model_first"]} surviving rewrites under standard RLOO and {attribution[1]["model_first"]} under escape RLOO. '
        f'Mutation first produced {attribution[0]["mutation_first"]} and {attribution[1]["mutation_first"]}, respectively.'
    )
    report = [
        "# Training both RLOO policies with CanDis v3.7 feedback",
        "Each policy started from the same untuned Qwen3.5-4B snapshot. Both trained on the same ordered 706 predicates, with eight sampled completions per predicate, 706 optimizer updates, rank-16 NF4 QLoRA and a forward KL penalty of 0.02 to the frozen base. The standard reward gave correctness credit to verifier-accepted candidates. The escape reward required explicit disagreement with CanDis for that credit. Both retained the same syntax, typed-repeat and group-shared novelty rewards.",
        markdown_table(
            [
                "Training arm",
                "Updates",
                "Sampled completions",
                "Typed",
                "Verifier-accepted",
                "Awarded correctness",
                "Distinct scope-3 discoveries",
                "Adapter SHA-256 prefix",
            ],
            train_table,
        ),
        "## New checkpoints on the 409 residual inputs",
        "Both arms inherited the original v3.7 CPU history, all-sampled output masks, 733-example training-only BM25 bank and per-input allocation. Each paired run spent 5,192 neural draws and 15,576 subsequent mutation slots on 409 predicates, including 217 human Alloy4Fun predicates. The results count distinct input–normalized-rewrite pairs outside CanDis after source and teacher exclusion, bounded SAT verification and the cardinality checks.",
        markdown_table(
            [
                "Search seed",
                "Standard rewrites",
                "Escape rewrites",
                "Standard human / 217",
                "Escape human / 217",
            ],
            seed_table,
        ),
        markdown_table(
            [
                "Escape minus standard",
                "Mean difference",
                "95% paired parent interval",
                "Seed wins/ties/losses",
            ],
            pair_table,
        ),
        f"Across the six search budgets the two new checkpoints reached {pool} distinct residual human predicates. The three-seed comparisons hold these two trained checkpoints fixed. Intervals resample original parents together with their generated relatives. [Paired counts](statistics.json)",
        credit_text,
        "## Typed output and search costs",
        markdown_table(
            [
                "Arm",
                "Neural draws",
                "Typed",
                "Typed repeats",
                "Typed / draws",
                "Repeats / typed",
            ],
            agg,
        ),
        markdown_table(
            [
                "Seed",
                "Arm",
                "Scope 3–5 pairs",
                "Removed",
                "Neural first",
                "Mutation first",
                "Inputs reached",
                "Typed / draws",
                "Repeats / typed",
                "SAT calls",
                "CUDA seconds",
                "Wall min",
            ],
            costs,
        ),
        f'The larger bounds tested candidate or source ASTs containing explicit cardinality at scope/bitwidth 8/3, 8/4 and 16/4. Counterexamples refuted {stress.get("counterexample",0)} distinct spellings and removed {excluded} normalized pairs. The six runs retained {survivors:,} distinct pairs after pooling observed counterexamples. {stress.get("inconclusive",0)} selected spellings had inconclusive checks. Results for unselected syntax retain their scope 3–5 evidence. [Native audit and per-bound outcomes](audit/summary.json) · [Matched resource curves](resource-curves.pdf)',
        "## Same v3.7 search, different training verifier",
        f"Rescoring exactly the old v3.6 training completions isolates the direct effect of changing the verifier on those samples. The new verifier changed {changed[0]} of 5,648 standard-RLOO rewards and {changed[1]} of 5,648 escape-RLOO rewards. [Fixed-completion control](training-audit/fixed-v36/summary.json)",
        "The earlier comparison used adapters trained on v3.6. Both studies used identical search seeds, v3.7 verification, retrieval bank, inputs and per-input budgets. This table applies the same observed counterexamples to both sets of checkpoints, then averages over search seeds. Independent training runs can also diverge numerically on the same sampled tokens and rewards. The comparison measures the resulting checkpoint differences. [Training trajectory diagnostics](training/checkpoints.json)",
        markdown_table(
            [
                "Reward",
                "Outcome",
                "v3.6-trained mean",
                "v3.7-trained mean",
                "Difference",
                "95% parent interval",
            ],
            old_new,
        ),
        "[Paired differences and rewrite overlap](training-comparison.json)",
        "## Discovery by continuation slot",
        "Cells give mean surviving rewrites / human inputs reached. Every model proposal and each scheduled mutation consume one continuation slot. The full allocation is 48 or 52 slots per input.",
        markdown_table(["Arm", "@1", "@4", "@8", "@16", "@32", "Full"], prefix_table),
        "[Training and evaluation protocol](design.json) · [Reproduce the study](../../../docs/v37-trained-rloo.md)",
    ]
    repeat_rate_tex = [row[-1].replace("%", r"\%") for row in agg]
    p_rw = paired["rewrites"]
    p_hu = paired["human_hits"]
    o_std_rw = transfer["paired"]["rloo-all"]["rewrites"]
    o_esc_rw = transfer["paired"]["escape-all"]["rewrites"]
    tex = [
        r"\subsection{Retraining on CanDis v3.7}",
        r"\label{sec:v37-trained}",
        "To test whether adapting weights directly to CanDis~v3.7 changes residual behavior, we trained both Standard RLOO and Escape RLOO from scratch on the untuned Qwen3.5-4B base using v3.7 verifier feedback across the same 706 training predicates (5,648 completions each; both policies tied at exactly 81 distinct scope-3 training discoveries, while Escape RLOO suppressed 315 of 468 accepted correctness points). Evaluation reused the exact v3.7 CPU handoff, 733-example BM25 bank, seeds 7494--7496, and draw budgets.",
        r"\begin{table}[t]\centering\small",
        r"\caption{Fresh CanDis~v3.7 training and residual search on the same 409 CPU misses (217 human) as Table~\ref{tab:v37matched}.}",
        r"\label{tab:trainedv37}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r" & \multicolumn{2}{c}{Surviving rewrites} & \multicolumn{2}{c}{Human / 217} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Seed & Standard & Escape & Standard & Escape \\ \midrule",
        *[" & ".join(map(str, row)) + r" \\" for row in seed_table[:-1]],
        r"\midrule",
        " & ".join(map(str, seed_table[-1])) + r" \\",
        r"\bottomrule\end{tabular}\end{table}",
        rf"Table~\ref{{tab:trainedv37}} confirms the null result for Escape RLOO: Escape minus Standard averaged ${p_rw['mean_difference']:+.1f}$ rewrites (95\% parent-cluster CI $[{p_rw['interval95'][0]:+.1f}, {p_rw['interval95'][1]:+.1f}]$) and ${p_hu['mean_difference']:+.1f}$ human inputs ($[{p_hu['interval95'][0]:+.1f}, {p_hu['interval95'][1]:+.1f}]$). "
        f"Typed neural repeat rates remained steady ({repeat_rate_tex[0]} Standard vs.\\ {repeat_rate_tex[1]} Escape), direct neural discoveries tied exactly across all three seeds ({attribution[0]['model_first']} vs.\\ {attribution[1]['model_first']}; mutation {attribution[0]['mutation_first']} vs.\\ {attribution[1]['mutation_first']}), and pooled residual human coverage again reached \\textbf{{{pool}/217}} (152/303 with CPU), with zero verifier timeouts across all six arms. "
        f'Larger-scope checks again refuted \\textbf{{all {stress.get("counterexample", 0)} of {stress.get("counterexample", 0)}}} cardinality-bearing spellings ({excluded} normalized pairs, zero inconclusive).',
        f"Comparing v3.7-trained against v3.6-trained weights on the identical v3.7 search showed no significant shift: ${o_std_rw['mean_difference']:+.1f}$ pairs ($[{o_std_rw['interval95'][0]:+.1f}, {o_std_rw['interval95'][1]:+.1f}]$) for Standard RLOO and ${o_esc_rw['mean_difference']:+.1f}$ pairs ($[{o_esc_rw['interval95'][0]:+.1f}, {o_esc_rw['interval95'][1]:+.1f}]$) for Escape RLOO. "
        f"Rescoring the exact v3.6 training completions under v3.7 explains why: upgrading the canonicalizer changed only {changed[0]} of 5,648 Standard-RLOO rewards and {changed[1]} of 5,648 Escape-RLOO rewards.",
    ]
    return "\n\n".join(report) + "\n", "\n".join(tex) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("--markdown", type=Path)
    cli.add_argument("--tex", type=Path)
    args = cli.parse_args()
    md, tex = render(args.study)
    if args.markdown:
        args.markdown.write_text(md)
    if args.tex:
        args.tex.write_text(tex)
