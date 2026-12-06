"""Render the measured five-arm frontier table for the anonymous paper."""
import argparse
import json
from pathlib import Path

POLICIES = [
    ("symbolic-single", "Symbolic, original menu"),
    ("symbolic-multi", "Symbolic, multi-hop"),
    ("bm25-open", "Hybrid, root prompt"),
    ("bm25-frontier", "Hybrid, frontier prompt"),
    ("bm25-frontier-rloo", "Hybrid, frontier prompt and RLOO"),
]
BUDGETS = (1, 4, 8, 16, 32)


def render(report):
    assert report["complete"] and report["cohort"] == 649 and report["budget"] == 32
    assert {arm for arm, _ in POLICIES} == set(report["equal_slots"])
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Search without replacement on 649 inputs. Each prefix reports distinct verified rewrites. The last three columns give measured costs through 32 slots per input, including startup. Wall and GPU times are rounded to seconds.}",
        r"\label{tab:frontier}",
        r"\centering\small",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"Policy & @1 & @4 & @8 & @16 & @32 & Wall (s) & SAT4J calls & GPU (s) \\",
        r"\midrule",
    ]
    for arm, name in POLICIES:
        ep, slots = report["endpoints"][arm], report["equal_slots"][arm]
        counts = [slots[str(k)]["discoveries"] for k in BUDGETS]
        lines.append(" & ".join([name, *map(str, counts), f"{ep['inclusive_wall_s']:,.0f}",
                                 f"{ep['sat_calls']:,}", f"{ep['inclusive_gpu_s']:,.0f}"]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def markdown(costs, replay):
    lines = [
        "# Frontier search results on frozen CanDis v3.6",
        "",
        "Each cell gives distinct normalized, verified nonteacher rewrites / inputs with a discovery. "
        "Each arm has 649 inputs, including 303 human Alloy4Fun predicates. Every credited rewrite passed "
        "verification against the original predicate at scopes 3, 4 and 5. Neural proposals count toward the slot budget.",
        "",
        "| Policy | @1 | @4 | @8 | @16 | @32 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, label in POLICIES:
        cells = []
        expected = costs["equal_slots"][arm]
        for b in map(str, BUDGETS):
            got = replay["metrics"][arm]["all"][b]
            assert got["discoveries"] == expected[b]["discoveries"] and got["inputs_with_discovery"] == expected[b]["inputs_hit"]
            cells.append(f"{got['discoveries']:,} / {got['inputs_with_discovery']}")
        lines.append("| " + " | ".join([label, *cells]) + " |")
    lines += ["", "## Measured cost at 32 slots per input", "",
              "Elapsed times include startup through the last completed result. The stream column uses CUDA events around "
              "model loading and batched decoding. Reserved time also charges intervals spent waiting for the CPU verifier. "
              "CPU times come from the dedicated serial reruns. Each arm had 20,768 slots.", "",
              "| Policy | Evaluated | Exhausted slots | Typed repeats / typed | Neural repeats / neural typed | Wall seconds | SAT4J calls | GPU stream seconds | GPU reserved seconds |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in POLICIES:
        totals = replay["metrics"][arm]["all"]["32"]
        ep = costs["endpoints"][arm]
        def repeats(k, n):
            return f"{totals[k]:,}/{totals[n]:,} ({totals[k]/totals[n]:.2%})" if totals[n] else "—"
        lines.append(f"| {label} | {totals['executed']:,} | {totals['slots']-totals['executed']:,} | "
                     f"{repeats('repeats','typed')} | {repeats('model_typed_repeats','model_typed')} | "
                     f"{ep['inclusive_wall_s']:,.1f} | {ep['sat_calls']:,} | {ep['inclusive_gpu_s']:,.1f} | "
                     f"{ep['reserved_gpu_s']:,.1f} |")
    lines += ["", "## Human and generated inputs at 32 slots", "",
              "The first two columns give discoveries / inputs reached. Off-menu means outside the unrestricted "
              "original mutation menu. The last column requires a neural off-menu discovery to be the first "
              "discovery of any kind for that input.", "",
              "| Policy | Human (303) | Generated (346) | Off-menu rewrites, both cohorts | Human inputs with an off-menu neural discovery | Human inputs with an off-menu neural first discovery |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in POLICIES:
        h, g = (replay["metrics"][arm][origin]["32"] for origin in ("alloy4fun","synthetic"))
        off_menu = h["outside_unrestricted_menu"] + g["outside_unrestricted_menu"]
        lines.append(f"| {label} | {h['discoveries']} / {h['inputs_with_discovery']} | {g['discoveries']} / "
                     f"{g['inputs_with_discovery']} | {off_menu:,} | {h['inputs_with_model_pivot']} | "
                     f"{h['first_discovery_by_off_menu_model']} |")
    lines += ["", "## Discoveries at a common resource cap", "",
              "Each row holds one resource fixed. Other resources can vary. Completed slots follow the actual execution order, "
              "eight predicates at a time. CPU methods can reach their endpoint using zero GPU seconds. "
              "The full curves include intermediate caps and the count of inputs started, completed and hit.", "",
              "| Resource cap | " + " | ".join(label for _, label in POLICIES) + " |",
              "| --- |" + " ---: |" * len(POLICIES)]
    for axis, text in (("inclusive_wall_s","wall seconds"), ("sat_calls","SAT4J calls"),
                       ("inclusive_gpu_s","GPU stream seconds"), ("reserved_gpu_s","reserved GPU seconds")):
        result = costs["resource_curves"][axis]["points"][-1]
        limit = format(result["limit"], "," if axis == "sat_calls" else ",.1f")
        lines.append(f"| {limit} {text} | "
                     + " | ".join(f"{result['arms'][arm]['discoveries']:,}" for arm, _ in POLICIES) + " |")
    lines += ["", "Using the complete multi-hop symbolic run as the budget gives the following head-to-head "
              "comparison. A cell gives discoveries / inputs reached by the cap.", "",
              "| Multi-hop budget | " + " | ".join(label for _, label in POLICIES) + " |",
              "| --- |" + " ---: |" * len(POLICIES)]
    for axis, text in (("inclusive_wall_s", "wall seconds"), ("sat_calls", "SAT4J calls")):
        result = costs["multihop_endpoint_caps"][axis]
        cells = [f"{result['arms'][arm]['discoveries']:,} / {result['arms'][arm]['inputs_hit']}"
                 for arm, _ in POLICIES]
        limit = format(result["limit"], "," if axis == "sat_calls" else ",.1f")
        lines.append(f"| {limit} {text} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired effects at 32 slots", "",
              "Differences compare the same 649 inputs. The 95% percentile intervals use 10,000 paired "
              "bootstrap samples of the 303 human parents, keeping their generated variants together. "
              "They describe variation across these inputs at the measured seed.", "",
              "| Policy change | Difference in rewrites (95% interval) | Difference in inputs reached (95% interval) |",
              "| --- | ---: | ---: |"]
    for before, after, label in (
            ("symbolic-single", "symbolic-multi", "Expand verified symbolic parents"),
            ("symbolic-multi", "bm25-open", "Add eight original-prompt BM25 model slots in place of mutations"),
            ("symbolic-multi", "bm25-frontier", "Add eight frontier-prompt BM25 model slots in place of mutations"),
            ("bm25-open", "bm25-frontier", "Show the latest verified pivot to the same model"),
            ("bm25-frontier", "bm25-frontier-rloo", "Use the RLOO+KL adapter in the same frontier search")):
        delta = replay["paired_at32_intervals"][f"{after} minus {before}"]
        cells = []
        for key in ("rewrites", "hit_inputs"):
            lo, hi = delta[f"{key}_interval95"]
            cells.append(f"{delta[f'{key}_delta']:+,} [{lo:+,}, {hi:+,}]")
        lines.append("| " + " | ".join([label, *cells]) + " |")
    lines += ["", "## Independent verification", "",
              f"Fresh frozen verifier workers reconfirmed all {replay['unique_positive_surfaces']:,} distinct "
              f"credited input/surface pairs. Normalizing and pooling the five arms gives "
              f"{replay['distinct_pairs']:,} distinct input/rewrite pairs. Each policy receives its own credit."]
    for row in replay["unresolved_replays"]:
        lines.append(f"The online search withheld credit for a candidate on input `{row['input_key']}`. "
                     f"The independent replay classified it as **{row['independent_outcome']}**.")
    lines += ["", "[Full resource curves](cost-curves.pdf) · [Cost data](cost-comparison.json) · "
              "[Per-origin results and paired intervals](discovery-summary.json) · [Feedback audit](feedback-audit.json) "
              "· [Direct RLOO comparison](symmetric/paired-direct.json) · [Human pivot diagnosis](../../../docs/human-pivots.md)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("costs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--replay", type=Path, help="Audited discovery summary for the Markdown tables")
    cli.add_argument("--markdown", type=Path, help="Write the complete search report")
    args = cli.parse_args()
    if bool(args.markdown) != bool(args.replay):
        cli.error("--markdown and --replay must be supplied together")
    report = json.loads(args.costs.read_text())
    args.output.write_text(render(report))
    if args.markdown:
        args.markdown.write_text(markdown(report, json.loads(args.replay.read_text())))
