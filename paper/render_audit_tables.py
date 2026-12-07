#!/usr/bin/env python3
"""Render gate-attrition and escape-family summary tables from frozen JSON evidence."""
import argparse
import json
from pathlib import Path


def render_attrition(attrition_path: Path, out_path: Path) -> None:
    data = json.loads(attrition_path.read_text())
    b8 = data["by_budget"]["8"]
    h_in = b8["alloy4fun"]["inputs_at_stage"]
    s_in = b8["synthetic"]["inputs_at_stage"]
    h_n = b8["alloy4fun"]["inputs"]
    s_n = b8["synthetic"]["inputs"]
    h_d = b8["alloy4fun"]["draws"]
    s_d = b8["synthetic"]["draws"]
    h_c = b8["alloy4fun"]["first_applicable_rejection_or_discovery"]["candis"]
    s_c = b8["synthetic"]["first_applicable_rejection_or_discovery"]["candis"]

    rows = [
        ("Scheduled inputs", h_n, s_n),
        ("$\\ge 1$ well-typed proposal", h_in["typed"], s_in["typed"]),
        ("Changed, distinct from teachers", h_in["nonteacher_changed_typed"], s_in["nonteacher_changed_typed"]),
        ("Equivalent at scope 3 + Rewarder", h_in["nonteacher_changed_equivalent"], s_in["nonteacher_changed_equivalent"]),
        ("Also outside CanDis (scopes 3--5)", h_in["distinct_verified"], s_in["distinct_verified"]),
        ("Also outside full root menu (pivot)", h_in["pivots"], s_in["pivots"]),
    ]

    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{Gate attrition across eight direct-RLVR draws per input (ordered checkpoint). "
        r"Top rows count inputs passing every preceding gate; bottom rows count changed, scope-3-equivalent "
        r"nonteacher draws absorbed by frozen CanDis v3.6.}",
        r"\label{tab:attrition}",
        r"\begin{tabular}{@{}lrr@{}}",
        r"\toprule",
        r"Gate (at 8 direct draws / input) & Human & Synthetic \\",
        r"\midrule",
    ]
    for idx, (label, hval, sval) in enumerate(rows):
        if idx == len(rows) - 1:
            lines.append(f"{label} & \\textbf{{{hval}}} & \\textbf{{{sval}}} \\\\")
        else:
            lines.append(f"{label} & {hval} & {sval} \\\\")
    lines.extend([
        r"\midrule",
        f"Changed equiv.\\ draws (scope 3) & {h_d['nonteacher_changed_equivalent']} & {s_d['nonteacher_changed_equivalent']} \\\\",
        f"\\quad Absorbed by CanDis v3.6 & {h_c} & {s_c} \\\\",
        f"\\quad Escaped CanDis (occurrences) & {h_d['nonteacher_changed_equivalent_outside_candis']} & {s_d['nonteacher_changed_equivalent_outside_candis']} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    out_path.write_text("\n".join(lines))


def fmt_triple(bucket: dict) -> str:
    if not bucket:
        return "0 / 0 / 0"
    return f"{bucket['pairs']} / {bucket['inputs']} / {bucket['human_parents']}"


def render_families(summary_path: Path, out_path: Path) -> None:
    data = json.loads(summary_path.read_text())
    cohorts = data["cohorts"]
    h_only = cohorts["hybrid_only"]["categories"]
    human = cohorts["human_neural_off_menu"]["categories"]
    union = cohorts["union"]["categories"]

    categories = [
        ("Unconditional (non-guard)", "unconditional"),
        ("Unconditional vacuous guard", "vacuous_guard"),
        ("Declaration-dependent (Z3 proof)", "declaration_dependent"),
        ("Relaxed CE; original proof open", "declaration_dependent_bounded"),
        ("Minimum universe size", "universe_cardinality_dependent"),
        ("Refuted at larger scope (\\texttt{\\#})", "counterexample_at_larger_scope"),
        ("Unresolved", "unresolved"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering\small",
        r"\caption{Whole-predicate classification of the 666 escape pairs from the frontier hybrid "
        r"(663 hybrid-only pairs and 63 human neural off-menu pairs, overlapping on 60). "
        r"Each cell gives \textbf{pairs / inputs / distinct Alloy4Fun parents}. "
        r"Every larger-scope refutation (24/24) involved explicit integer cardinality (\texttt{\#}).}",
        r"\label{tab:families}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrr@{}}",
        r"\toprule",
        r"Whole-predicate classification & Hybrid only & Human off-menu & Union \\",
        r"\midrule",
    ]
    for label, key in categories:
        lines.append(
            f"{label} & {fmt_triple(h_only.get(key))} & {fmt_triple(human.get(key))} & {fmt_triple(union.get(key))} \\\\"
        )
    lines.extend([
        r"\midrule",
        f"\\textbf{{Total}} & {fmt_triple(cohorts['hybrid_only']['total'])} & "
        f"{fmt_triple(cohorts['human_neural_off_menu']['total'])} & "
        f"{fmt_triple(cohorts['union']['total'])} \\\\",
        r"\bottomrule",
        r"\end{tabular*}",
        r"\end{table*}",
        "",
    ])
    out_path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attrition-json", type=Path)
    parser.add_argument("--attrition-tex", type=Path)
    parser.add_argument("--families-json", type=Path)
    parser.add_argument("--families-tex", type=Path)
    args = parser.parse_args()
    if args.attrition_json and args.attrition_tex:
        render_attrition(args.attrition_json, args.attrition_tex)
    if args.families_json and args.families_tex:
        render_families(args.families_json, args.families_tex)


if __name__ == "__main__":
    main()
