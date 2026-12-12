"""Cross-reference audited human coverage without mixing the two search budgets."""

import argparse
import csv
from io import StringIO
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from v37_next_compare import DIAGNOSTIC, FRESH, HARD, ORIGINAL, ROOT, plan
from v37_next_native import PASS, PINS, seal, validate

EVIDENCE = HARD.parent
OUT = EVIDENCE / "next-round"
STUDIES = [
    *PINS,
    ORIGINAL,
    EVIDENCE / "escape-families",
    EVIDENCE / "escape-laws-lean",
    EVIDENCE / "next-embargo",
    EVIDENCE / "untuned-residual",
    EVIDENCE / "hard-screen",
    EVIDENCE / "hard-proposals",
    EVIDENCE / "hard-experts",
    HARD,
    EVIDENCE / "hard-sensitivity",
    DIAGNOSTIC,
]


def description():
    for directory in STUDIES:
        validate(directory, PINS.get(directory))
    return dict(
        synthesis_only=True,
        selection="Fresh seeds on human predicates. Grade using the pooled veto within each registered study. Do not compare the two budgets as matched arms.",
        pooled="An input counts once across three seeds. Column values in the TSV count successful seeds (0 to 3). NA means the predicate was ineligible.",
        post_hoc="Historical-miss and problem-group breakdowns are descriptive.",
        registered_contrasts="See the parent study audit/summary.json files for paired intervals on means per seed.",
        seeds=list(FRESH),
        adapters=read(HARD / "audit/summary.json")["adapters"],
        dependencies={p.name: file_hash(p / "SHA256SUMS") for p in STUDIES},
        resource_curves={
            n: file_hash(EVIDENCE / n)
            for n in (
                "hard-sensitivity/resource-curves.json",
                "hard-residual/audit/resource-curves.jsonl.gz",
                "diagnostic-feedback/audit/resource-curves.jsonl.gz",
            )
        },
        sources={
            str(p.relative_to(ROOT)): file_hash(p)
            for p in (Path(__file__).resolve(), ROOT / "scripts/v37_next_figure.py")
        },
    )


def hits(study, eligible):
    _, arms, _, _ = plan(study)
    counts = read(study / "audit/summary.json")["runs"]
    valid = {
        (r["input_key"], r["candidate"])
        for r in rows(study / "audit/quality.jsonl.gz")
        if r["nontrivial"]
    }
    data = {f"{s}/{a}": (set(), set()) for a in arms for s in FRESH}
    for r in rows(study / "audit/pairs.jsonl.gz"):
        if r["pooled_stress"] not in PASS or r["origin"] != "alloy4fun":
            continue
        k = r["input_key"]
        require(k in eligible, "Unexpected human predicate")
        for label, arm in r["arms"].items():
            if label in data:
                any_hit, filtered = data[label]
                any_hit.add(k)
                if (k, arm["candidate"]) in valid:
                    filtered.add(k)
    for label, (any_hit, filtered) in data.items():
        require(
            len(any_hit) == counts[label]["human_hits"]
            and len(filtered) == counts[label]["clean_human_hits"],
            f"Coverage mismatch for {label}",
        )
    return {
        f"{a}_{metric}": {
            k: sum(k in data[f"{s}/{a}"][i] for s in FRESH) for k in eligible
        }
        for a in arms
        for i, metric in enumerate(("reached", "filtered"))
    }


def calculate():
    people = {
        r["input_key"]: r
        for r in rows(DIAGNOSTIC / "covariates/per-input.jsonl.gz")
    }
    missing = {r["input_key"] for r in read(ORIGINAL / "unreached-human.json")}
    require(
        len(people) == 217
        and len(missing) == 146
        and missing
        == {k for k, r in people.items() if r["historical_status"] == "unreached"},
        "Changed selection",
    )
    data = {**hits(HARD, people), **hits(DIAGNOSTIC, missing)}
    groups = {v["group"].split("/")[0] for v in people.values()}
    subsets = dict(all=set(people), historical_misses=missing)
    for group in sorted(groups):
        keys = {k for k, v in people.items() if v["group"].split("/")[0] == group}
        subsets[group] = keys
        subsets[f"{group}_misses"] = keys & missing
    summary = {
        name: dict(
            inputs=len(keys),
            pooled={
                field: sum(column[k] > 0 for k in keys)
                for field, column in data.items()
                if keys <= column.keys()
            },
        )
        for name, keys in subsets.items()
    }
    for metric in ("reached", "filtered"):
        control = {k for k in missing if data[f"control_{metric}"][k]}
        diagnostic = {k for k in missing if data[f"diagnostic_{metric}"][k]}
        summary["historical_misses"][f"feedback_{metric}"] = dict(
            both=len(control & diagnostic),
            control_only=len(control - diagnostic),
            diagnostic_only=len(diagnostic - control),
            neither=len(missing - control - diagnostic),
        )
    stream = StringIO()
    table = csv.writer(stream, delimiter="\t", lineterminator="\n")
    table.writerow(["input_key", "group", "historical_status", "flags", *data])
    for k, r in sorted(people.items()):
        table.writerow(
            [k, r["group"], r["historical_status"], ",".join(r["flags"])]
            + [column.get(k, "NA") for column in data.values()]
        )
    return summary, stream.getvalue()


def main(publish):
    design = description()
    summary, table = calculate()
    if publish:
        require(not (OUT / "SHA256SUMS").exists(), "Already sealed")
        for name in ("README.md", "comparison.png", "comparison.pdf"):
            require((OUT / name).is_file(), f"Missing {name}")
        write(OUT / "design.json", design)
        write(OUT / "coverage.json", summary)
        (OUT / "human-coverage.tsv").write_text(table)
        seal(OUT)
    validate(OUT)
    require(
        read(OUT / "design.json") == design
        and read(OUT / "coverage.json") == summary
        and (OUT / "human-coverage.tsv").read_text() == table,
        "Changed study receipts or human reach",
    )
    print("Verified separate coverage counts for all 217 human inputs and 146 historical misses.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish", action="store_true")
    main(cli.parse_args().publish)
