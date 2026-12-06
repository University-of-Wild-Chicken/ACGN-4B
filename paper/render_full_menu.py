#!/usr/bin/env python3
"""Publish the post-cardinality, full-menu comparison from the sealed 406-input study."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from render_escape import markdown_table

POLICIES = {
    "rloo-discoveries": "RLOO, discoveries blocked",
    "rloo-all": "RLOO, all samples blocked",
    "escape-all": "Escape RLOO, all samples blocked",
}
POST = "after_observed_counterexamples"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(root, markdown, tex):
    cpu = read(root / "cpu-audit/summary.json")
    audit = read(root / "audit/summary.json")
    pairs_path = root / "audit/pairs.jsonl.gz"
    expected = dict(
        reversed(line.split("  ", 1))
        for line in (root / "audit/SHA256SUMS").read_text().splitlines()
    )
    if any(sha(root / "audit" / name) != digest for name, digest in expected.items()):
        raise ValueError("Audit archive changed")
    if (
        cpu["cpu_draws_sha256"] != audit["handoff"]["cpu_draws_sha256"]
        or cpu["full_root_sha256"] != audit["handoff"]["full_root_native_sha256"]
        or cpu["ledger_sha256"] != sha(root / "cpu-audit/pairs.jsonl.gz")
    ):
        raise ValueError("Different shared CPU evidence")
    with gzip.open(pairs_path, "rt") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    primary, origins, pipeline, costs, prefixes, latex = [], [], [], [], [], []
    for arm, label in POLICIES.items():
        metrics = audit["arms"][arm]
        registered = metrics["registered"]["all"]
        kept = metrics[POST]
        all_, human = kept["all"], kept["alloy4fun"]
        inconclusive = (
            all_["discoveries"]
            - metrics["after_excluding_inconclusive_selected"]["all"]["discoveries"]
        )
        stats = metrics["search"]["all"]
        actual = read(root / arm / "summary.json")
        end = actual["end_to_end"]
        if (
            stats["neural_draws"] != 5192
            or stats["slots"] != 20768
            or not actual["complete_dataset"]
        ):
            raise ValueError("Unmatched continuation draw budget")
        if (
            end["discoveries"]
            != registered["discoveries"] + cpu["registered"]["all"]["discoveries"]
        ):
            raise ValueError("CPU and neural discovery totals do not reconcile")
        numbers = [
            registered["discoveries"],
            registered["discoveries"] - all_["discoveries"],
            all_["discoveries"],
            all_["hit_inputs"],
            human["hit_inputs"],
        ]
        primary.append([label, *numbers, inconclusive])
        latex.append([label, *numbers])
        origins.append(
            [
                label,
                human["discoveries"],
                kept["synthetic"]["discoveries"],
                all_["model_discoveries"],
                all_["mutation_discoveries"],
            ]
        )
        common = cpu[POST]["all"]
        pipeline.append(
            [
                label,
                common["discoveries"] + all_["discoveries"],
                common["hit_inputs"] + all_["hit_inputs"],
                cpu[POST]["alloy4fun"]["hit_inputs"] + human["hit_inputs"],
            ]
        )
        costs.append(
            [
                label,
                f'{stats["typed_neural_repeat_rate"]:.1%}',
                f'{end["sat_calls"]:,}',
                f'{end["gpu_s"]:,.0f}',
                f'{end["wall_s"]/60:.1f}',
            ]
        )
        cells = []
        for cap in (1, 4, 8, 16, 32):
            early = [
                (r["input_key"], r["normalized_candidate"])
                for r in pairs
                if r["pooled_stress"] != "counterexample"
                and arm in r["arms"]
                and r["arms"][arm]["residual_slot"] <= cap
            ]
            cells.append(f"{len(early)} / {len({k for k, _ in early})}")
        prefixes.append([label, *cells])

    def table(heads, data):
        return markdown_table(["Arm", *heads], data)

    intervals = read(root / "paired-intervals.json")["populations"]
    intervals_table = []
    for population, name in (
        ("all", "All residual inputs"),
        ("human", "Human residual inputs"),
    ):
        group = intervals[population]
        origin = "all" if population == "all" else "alloy4fun"
        for arm, recount in group["arms"].items():
            counts = audit["arms"][arm][POST][origin]
            if (recount["inputs_hit"], recount["rewrites"]) != (
                counts["hit_inputs"],
                counts["discoveries"],
            ):
                raise ValueError("Bootstrap counts differ from the native audit")
        effect = group["escape_minus_rloo"]
        cells = [name, str(group["parent_clusters"])]
        for metric in ("rewrites", "hit_inputs"):
            lower, upper = effect[metric + "_interval95"]
            cells.append(f'{effect[metric + "_delta"]:+d} [{lower:+d}, {upper:+d}]')
        intervals_table.append(cells)

    if markdown:
        markdown.write_text(
            "\n\n".join(
                [
                    "# Full neural budget on the 406 CPU misses",
                    "All three arms spent 5,192 neural draws on the same 216 human Alloy4Fun and 190 generated predicates. The CPU found 1,100 rewrites on 243 of the original 649 inputs before routing. The primary outcome counts distinct normalized nonteacher rewrites outside frozen CanDis under the original declarations.",
                    "## After the larger-scope cardinality checks",
                    table(
                        [
                            "Registered pairs",
                            "Refuted",
                            "Surviving pairs",
                            "Inputs reached / 406",
                            "Human inputs reached / 216",
                            "Inconclusive among survivors",
                        ],
                        primary,
                    ),
                    "Every registered pair passed scopes 3, 4 and 5. When either endpoint used cardinality, we also tested scope/bitwidth 8/3, 8/4 and 16/4. A concrete counterexample to any credited spelling removes that normalized pair from every arm. Pairs outside the cardinality selection retain their original bounded evidence.",
                    table(
                        [
                            "Pairs on human inputs",
                            "Pairs on generated inputs",
                            "Direct neural pairs",
                            "Mutation pairs",
                        ],
                        origins,
                    ),
                    "### Escape reward versus the original reward with the same all-sampled mask",
                    markdown_table(
                        [
                            "Population",
                            "Parent clusters",
                            "Net rewrites [95% interval]",
                            "Net inputs reached [95% interval]",
                        ],
                        intervals_table,
                    ),
                    "The intervals use 10,000 paired resamples of human-parent clusters for this training and search seed. Generated variants stay with their human parent. [Independent recount and intervals](paired-intervals.json)",
                    "## Complete CPU and neural pipelines",
                    table(
                        [
                            "Surviving pairs",
                            "Inputs reached / 649",
                            "Human inputs reached / 303",
                        ],
                        pipeline,
                    ),
                    table(
                        [
                            "Typed neural repeat rate",
                            "End-to-end SAT calls",
                            "CUDA-stream seconds",
                            "Wall minutes",
                        ],
                        costs,
                    ),
                    "CPU costs are charged once per pipeline. Wall time includes the search stages and excludes the independent post-search audit. CPU-stage timing includes concurrent host validation. Typed repeats count earlier normalized keys among well-typed model outputs.",
                    "## Discovery prefixes after cardinality checks",
                    "Each cell gives surviving pairs / inputs reached by that many continuation slots per input. Slots include neural proposals, mutations and exhausted mutation slots. The full budget uses 48 or 52 continuation slots per input.",
                    table(["@1", "@4", "@8", "@16", "@32"], prefixes),
                    "[Comparison protocol and reproduction](README.md) · [Paired comparisons, per-origin counts and scope outcomes](audit/summary.json) · [Per-input audit](audit/per-input.jsonl.gz) · [Shared CPU audit](cpu-audit/summary.json)",
                ]
            )
            + "\n"
        )
    if tex:
        lines = [
            r"\begin{table}[t]",
            r"\centering\small",
            r"\caption{Fresh full-menu residual search. Each arm spends all 5,192 neural draws on 406 CPU misses. Pairs are measured before and after the larger-scope cardinality checks. The last two columns count inputs with a surviving rewrite.}",
            r"\label{tab:full-menu-406}",
            r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
            r"Policy & Raw & Refuted & Kept & /406 & /216 human \\ \midrule",
        ]
        for label, *values in latex:
            short = {
                "RLOO, discoveries blocked": "RLOO, disc.",
                "RLOO, all samples blocked": "RLOO, all",
                "Escape RLOO, all samples blocked": "Escape, all",
            }[label]
            lines.append(" & ".join([short, *map(str, values)]) + r" \\")
        lines.extend([r"\bottomrule\end{tabular}", r"\end{table}"])
        tex.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--markdown", type=Path)
    cli.add_argument("--tex", type=Path)
    args = cli.parse_args()
    render(args.evidence, args.markdown, args.tex)
