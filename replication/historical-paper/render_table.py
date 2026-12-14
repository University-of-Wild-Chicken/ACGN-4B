"""Render the paper's discovery and coverage table from audited cumulative counts."""
import argparse
import json
from pathlib import Path


BUDGETS = (1, 4, 8, 16, 32)
LABELS = {
    "uniform": "Uniform mutation",
    "pure": "Direct RLVR",
    "always_root": "Model then original",
    "hybrid": "Model then pivots",
    "accumulating": "Rolling expansion",
}


def render(path):
    data = json.loads(path.read_text())["rows"]
    cells = {(r["arm"], r["budget"]): r for r in data}
    expected = {(name, k) for name in LABELS for k in BUDGETS}
    if len(data) != len(expected) or cells.keys() != expected:
        raise ValueError("Expected all five methods at the five registered budgets")
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Verified discoveries at five cumulative draw budgets. Each cell reports distinct input/rewrite pairs followed by inputs with at least one discovery, out of 649. The budget includes every model completion and mutation proposal.}",
        r"\label{tab:budgets}",
        r"\centering",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrr@{}}",
        r"\toprule",
        r"Method & @1 & @4 & @8 & @16 & @32 \\",
        r"\midrule",
    ]
    for arm, label in LABELS.items():
        values = []
        for budget in BUDGETS:
            row = cells[arm, budget]
            if row["draws"] != 649 * budget or row["inputs"] != 649:
                raise ValueError(f"Draw budget differs for {arm} at {budget}")
            values.append(f'{row["distinct_verified"]} / {row["hit_inputs"]}')
        lines.append(" & ".join([label, *values]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular*}", r"\end{table*}", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.table))
