"""Rebuild the hard-training and shared-frontier tables from sealed v3.7 results."""

from collections import defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent / "evidence/v3.7"
SEEDS = (7497, 7498, 7499)
HARD = "hard-residual"
MIX = "sft-mix"
PINS = {
    "expanded-control": "ae0f63ee8668e01faf1cf020fed56c88a3cd5a70f90b57feb0724c454e1913a4",
    "expanded-support": "e43453ffbb4fb6e782a3c9e0bbfe833458672375274865678be111b656e6aec2",
    HARD: "13e247d7f2d862cdf4c39c6bcad20f54afc8acdfd9a1dc890982ec747c4a1e8b",
    MIX: "e671f4f416c9cf6017a9f2a8bbb50faddbf7052008f553ac05776aeba008d348",
    "sft-only": "d86e8b5b3639793ad315d3ae9c57ed2fec9eaa972ca8580744125fb0673808fc",
    "sft-rlvr": "5678ae932d61ca2d51c32efb6b3e25f43f965c372cb1f51763b9cbabb3a2a3f1",
}
HARD_ARMS = {
    "untuned": "Untuned Qwen",
    "rloo-all": "Standard RLOO",
    "hard-a": "RLVR on CPU misses",
    "hard-b": "SFT then RLVR on CPU misses",
}
MIX_ARMS = {"sft-only": "SFT-only", "sft-rlvr": "RLVR child", MIX: "50/50 mix"}


@lru_cache(maxsize=None)
def manifest(study):
    data = (ROOT / study / "SHA256SUMS").read_bytes()
    if sha256(data).hexdigest() != PINS[study]:
        raise ValueError(f"Changed study manifest for {study}")
    return {p: h for h, p in (line.split("  ", 1) for line in data.decode().splitlines())}


def sealed(study, name):
    data = (ROOT / study / name).read_bytes()
    if sha256(data).hexdigest() != manifest(study)[name]:
        raise ValueError(f"Changed evidence in {study}/{name}")
    return data


def runs(study, arms):
    design = json.loads(sealed(study, "design.json"))
    audit = json.loads(sealed(study, "audit/summary.json"))
    if not (
        design["release"]["tag"] == "v3.7"
        and design["seeds"][-3:] == list(SEEDS)
        and design["draws_per_seed_arm"] == 5192
        and design["mutation_slots_per_seed_arm"] == 15576
        and design["residual_predicates"] == 409
        and design["human_residual_predicates"] == 217
    ):
        raise ValueError(f"Wrong study design in {study}")
    by_arm = defaultdict(list)
    for arm in arms:
        # The mixture audit reuses the sealed solo ledgers from the two earlier studies.
        folder = arm if study == MIX else HARD
        for seed in SEEDS:
            label = f"{seed}/{arm}"
            run = json.loads(sealed(folder, f"seed-{seed}/{arm}/summary.json"))
            row = audit["runs"][label]
            if not (
                run["complete"]
                and run["complete_dataset"]
                and run["arm"] == arm
                and run["inputs"] == 409
                and run["model_draws"] == 5192
                and run["slots"] == 20768
                and row["sat_calls"] == run["sat_calls"]
                and isclose(row["cuda_stream_s"], run["inclusive_gpu_s"])
                and isclose(row["typed_rate"], row["typed"] / run["model_draws"])
                and isclose(row["typed_repeat_rate"], row["typed_repeats"] / row["typed"])
            ):
                raise ValueError(f"Inconsistent search budget or denominators for {label}")
            if arm == MIX and audit["routes"][label]["neural"] != {
                "sft-only": 2596,
                "sft-rlvr": 2596,
            }:
                raise ValueError(f"Unbalanced mixture for {seed}")
            by_arm[arm].append(row)
    return by_arm


def averages(records, fields):
    return [mean(r[k] for r in records) for k in fields]


def base(arm, records):
    # Average the three within-run percentages, rather than pooling typed draws across seeds.
    typed, repeats, pairs, humans = averages(
        records, ("typed_rate", "typed_repeat_rate", "pairs", "human_hits")
    )
    return rf"{arm} & {100*typed:.2f} & {100*repeats:.2f} & {pairs:.1f} & {humans:.1f}"


def hard_table():
    lines = [r"""\begin{table*}[t]
\centering\small
\caption{Choosing training data. Each row averages three searches on the same 409 inputs with 5,192 model draws per search.
Repeats count normalized duplicates among typed neural draws. Human coverage counts predicates with any verified pair out of 217.
Filtered pairs also pass the first-order and artifact checks. The supervised run in this table has a different training trajectory from the matched parent and child.}
\label{tab:hard}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Neural draws (\%)} & \multicolumn{3}{c}{Verified results} & \multicolumn{2}{c}{Search cost} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(l){7-8}
Policy & Typed & Repeated & Pairs & Human inputs & Filtered pairs & SAT calls & CUDA (s) \\
\midrule"""]
    for arm, records in runs(HARD, HARD_ARMS).items():
        clean, sat, gpu = averages(records, ("clean", "sat_calls", "cuda_stream_s"))
        lines.append(
            base(HARD_ARMS[arm], records) + rf" & {clean:.1f} & {sat:,.0f} & {gpu:,.0f} \\"
        )
    return "\n".join(lines) + END


def mixture_table():
    comparison = json.loads(sealed(MIX, "comparison/summary.json"))
    keys = defaultdict(set)
    direct_counts = defaultdict(int)
    for raw in gzip.decompress(sealed(MIX, "comparison/novelty.jsonl.gz")).splitlines():
        event = json.loads(raw)
        if event["strict_outside"]:
            seed, arm = event["label"].split("/")
            if int(seed) not in SEEDS or arm not in MIX_ARMS:
                raise ValueError("Unexpected policy or search seed in the mixture ledger")
            keys[event["label"]].add((event["input_key"], event["normalized_candidate"]))
            direct_counts[event["label"]] += int(event["direct"])
    lines = [r"""\begin{table*}[t]
\centering\small
\caption{Choosing a search policy. All three use mutation and 5,192 neural draws per run. Repeats use typed draws as the denominator. Human coverage is out of 217. Each column gives the mean over three seeds except the last, which counts distinct strict pairs in the union.}
\label{tab:mix}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Neural draws (\%)} & \multicolumn{2}{c}{All verified} & \multicolumn{4}{c}{Strict pairs and coverage} & Pooled \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-9}\cmidrule(l){10-10}
Policy & Typed & Repeated & Pairs & Human inputs & Pairs & Direct & Descendants & Human inputs & Strict pairs \\
\midrule"""]
    for arm, records in runs(MIX, MIX_ARMS).items():
        stats = []
        for seed, row in zip(SEEDS, records):
            label = f"{seed}/{arm}"
            r = comparison["runs"][label]
            strict = r["strict_outside"]
            direct = r["strict_direct_outside"]["pairs"]
            descendants = r["strict_descendant_outside"]["pairs"]
            if (
                r["surviving"]["pairs"] != row["pairs"]
                or r["surviving"]["human_inputs"] != row["human_hits"]
                or strict["pairs"] != direct + descendants
                or len(keys[label]) != strict["pairs"]
                or direct_counts[label] != direct
            ):
                raise ValueError(f"Inconsistent mixture results for {seed}/{arm}")
            stats.append((strict["pairs"], direct, descendants, strict["human_inputs"]))
        pooled = len(set().union(*(keys[f"{seed}/{arm}"] for seed in SEEDS)))
        if pooled != comparison["unions"][arm]["strict_outside"]["pairs"]:
            raise ValueError(f"Changed deduplicated total for {arm}")
        cells = "".join(f" & {mean(column):.1f}" for column in zip(*stats))
        lines.append(base(MIX_ARMS[arm], records) + cells + rf" & {pooled} \\")
    return "\n".join(lines) + END


def resource_table():
    comparison = json.loads(sealed(MIX, "comparison/summary.json"))
    runs_by_label = comparison["runs"]
    lines = [r"""\begin{table}[t]
\centering\small
\caption{Mean pairs beyond expanded symbolic support. The first three rows apply cumulative filters at full budget. The last three count strict pairs up to a common resource cap, varying one limit at a time. Time limits are rounded for display.}
\label{tab:limits}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
Criterion & SFT & Child & Mix \\
\midrule"""]
    for field, title in [
        ("outside_support", "Verified"),
        ("filtered_outside", "Filtered"),
        ("strict_outside", "Strict"),
    ]:
        values = [
            mean(runs_by_label[f"{seed}/{arm}"][field]["pairs"] for seed in SEEDS)
            for arm in MIX_ARMS
        ]
        lines.append(title + "".join(f" & {v:.1f}" for v in values) + r" \\")
    lines.append(r"\midrule")
    for field, unit in [("sat_calls", "SAT calls"), ("wall_s", "wall s"), ("cuda_stream_s", "CUDA s")]:
        limit = comparison["common_caps"][field]
        row = f"{limit['cap']:,.0f} {unit}"
        for arm in MIX_ARMS:
            prefix = []
            for seed in SEEDS:
                label = f"{seed}/{arm}"
                value = limit["per_run"][label]
                if not 0 <= value <= runs_by_label[label]["strict_outside"]["pairs"]:
                    raise ValueError(f"Inconsistent {field} prefix for {label}")
                prefix.append(value)
            if not isclose(mean(prefix), limit["means"][arm]):
                raise ValueError(f"Inconsistent {field} mean for {arm}")
            row += f" & {mean(prefix):.1f}"
        lines.append(row + r" \\")
    return "\n".join(lines) + END.replace("table*", "table")


END = r"""
\bottomrule
\end{tabular*}
\end{table*}
"""


if __name__ == "__main__":
    hard, mixed, limits = hard_table(), mixture_table(), resource_table()
    (PAPER / "hard-table.tex").write_text(hard)
    (PAPER / "mixture-table.tex").write_text(mixed)
    (PAPER / "resource-table.tex").write_text(limits)
