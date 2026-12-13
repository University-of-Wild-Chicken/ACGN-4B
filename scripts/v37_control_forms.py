"""Sensitivity of the normalized-key result to matching canonical output forms."""

from collections import defaultdict
from pathlib import Path
import csv
from io import StringIO

from audit_pivot32 import file_hash, read, require, rows, write
from v37_control_novelty import OUT, GEN, SFT, HARD, FRESH, PRIOR, key
from v37_next_compare import groups_for
from v37_audit_native import schedule, publish_rows
from v37_next_native import validate
import numpy as np

FORMS = GEN.parent / "expanded-forms"


def count(units, human):
    inputs = {k for k, _ in units}
    return dict(
        unique=len(units),
        inputs=len(inputs),
        human_inputs=len(inputs & human),
        human=sum(k in human for k, _ in units),
    )


def get_panel(records, arms, human):
    def summary(items):
        groups = {}
        for label, field in [
            ("observed", "different_verified_form"),
            ("support", "different_support_form"),
        ]:
            selected = [r for r in items if r[field]]
            all_forms = {(d["input_key"], d["canonical"]) for d in selected}
            direct = {(d["input_key"], d["canonical"]) for d in selected if d["stage"] == "model"}
            groups[label] = dict(
                normalized=count({key(d) for d in selected}, human),
                canonical=count(all_forms, human),
                direct_canonical=count(direct, human),
                descendants_only=count(all_forms - direct, human),
            )
        return groups

    runs = {
        f"{s}/{a}": summary([r for r in records if r["label"] == f"{s}/{a}"])
        for s in FRESH
        for a in arms
    }
    unions = {a: summary([r for r in records if r["label"].split("/")[1] == a]) for a in arms}
    return runs, unions


def paired(records, inputs):
    groups = groups_for(inputs)[False]
    metrics = ("strict_forms", "strict_direct_forms")
    arrays = {}
    for a in ("hard-b", "sft-only"):
        by_seed = []
        for s in FRESH:
            cells = defaultdict(set)
            for r in records:
                if r["label"] == f"{s}/{a}" and r["different_support_form"]:
                    cells[r["input_key"], 0].add(r["canonical"])
                    if r["stage"] == "model":
                        cells[r["input_key"], 1].add(r["canonical"])
            by_seed.append([[sum(len(cells[k, j]) for k in g) for j in range(2)] for g in groups])
        arrays[a] = np.array(by_seed)
    arrays["hard-b minus sft-only"] = arrays["hard-b"] - arrays["sft-only"]
    n = len(groups)
    bootstrap = np.random.default_rng(7493).multinomial(n, np.full(n, 1 / n), size=10000)
    results = {}
    for name, arr in arrays.items():
        dist = bootstrap @ arr.mean(axis=0)
        results[name] = {
            m: dict(
                per_seed=arr[:, :, j].sum(axis=1).tolist(),
                mean=float(arr[:, :, j].sum(axis=1).mean()),
                paired95=np.percentile(dist[:, j], [2.5, 97.5]).tolist(),
            )
            for j, m in enumerate(metrics)
        }
    return results


def compute(ledger, include_sft):
    validate(FORMS)
    forms = {r["input_key"]: r for r in rows(FORMS / "forms.jsonl.gz")}
    inputs = {k: r for k, r in schedule().items() if k in forms}
    human = {k for k, r in inputs.items() if r["origin"] == "alloy4fun"}
    require(len(inputs) == 409 and len(human) == 217, "Wrong symbolic form cohort")
    supported = {k: set(r["canonical_keys"]) for k, r in forms.items()}
    ids = {r["input_key"]: r["id"] for r in inputs.values()}
    require(all(ids[k] == r["id"] for k, r in forms.items()), "Canonical cohort identity mismatch")
    observed = defaultdict(set)
    symbolic = {
        (r["input_key"], r["candidate"])
        for r in rows(GEN / "pairs.jsonl.gz")
        if r["pooled_stress"] in {"outside_selection", "passed_all_stress_bounds"}
    }
    for archive in sorted(GEN.glob("shards/*/audit/bounded.jsonl.gz")):
        for r in rows(archive):
            k = r["input_key"]
            if (k, r["candidate"]) in symbolic:
                digest = r["scope3"]["candidate_canonical"]
                require(digest and digest in supported[k], "Unaccounted symbolic canonical form")
                observed[k].add(digest)
                symbolic.remove((k, r["candidate"]))
    require(not symbolic, "Unreplayed symbolic result")
    audit = (SFT if include_sft else HARD) / "audit"
    from v37_expanded_forms import compare_audit

    shared = compare_audit(FORMS, audit)
    require(
        not shared["failures"] and shared.get("matched", 0) == shared["shared"],
        "Shared spelling canonicalization disagreement",
    )
    keys = {
        (r["input_key"], r["candidate"]): r["scope3"].get("candidate_canonical")
        for r in rows(audit / "bounded.jsonl.gz")
    }
    selected = []
    all_forms = defaultdict(set)
    for d in ledger:
        k = d["input_key"]
        digest = keys[k, d["candidate"]]
        require(digest and len(digest) == 64, "Missing confirmed canonical digest")
        all_forms[d["label"].split("/")[1]].add((k, digest))
        if d["strict_outside"]:
            selected.append(
                dict(
                    input_key=k,
                    normalized_candidate=d["normalized_candidate"],
                    canonical=digest,
                    origin=d["origin"],
                    stage=d["stage"],
                    label=d["label"],
                    different_verified_form=digest not in observed[k],
                    different_support_form=forms[k]["complete"] and digest not in supported[k],
                )
            )
    arms = (*PRIOR, "sft-only") if include_sft else PRIOR
    runs, unions = get_panel(selected, arms, human)
    summary = dict(
        post_hoc=True,
        method="Restrict to strict normalized-key escapes. Count distinct (input, CanDis v45 candidate digest). "
        "Observed excludes all verified symbolic forms. Support excludes all enumerated forms and every input with incomplete canonicalization. Direct requires a first model promotion.",
        source_sha256=file_hash(Path(__file__)),
        forms_sha256=file_hash(FORMS / "SHA256SUMS"),
        shared_spelling_replay=shared,
        incomplete_inputs=sorted(k for k, r in forms.items() if not r["complete"]),
        runs=runs,
        unions=unions,
    )
    if include_sft:
        summary["paired"] = paired(selected, {k: x for k, x in inputs.items() if forms[k]["complete"]})
        for a, b in (("hard-b", "sft-only"), ("sft-only", "hard-b")):
            x = [d for d in selected if d["label"].endswith("/" + a) and d["different_support_form"]]
            summary[a + "_absent_from_any_" + b] = {
                name: count(
                    {(r["input_key"], r["canonical"]) for r in x if not direct or r["stage"] == "model"}
                    - all_forms[b],
                    human,
                )
                for name, direct in [("all", False), ("direct", True)]
            }
    return summary, selected


def escape_table(ledger, canonical, missing):
    stream = StringIO()
    table = csv.writer(stream, delimiter="\t", lineterminator="\n")
    table.writerow(
        [
            "policy",
            "seed",
            "input_key",
            "input_id",
            "origin",
            "stage",
            "normalized_key",
            "canonical_form",
            "canonical_comparison",
            "source",
            "rewrite",
        ]
    )
    index = {(r["input_key"], r["normalized_candidate"], r["label"]): r for r in canonical}
    labels = {"sft-only", "hard-b"}
    data = schedule()
    for r in ledger:
        seed, policy = r["label"].split("/")
        if not r["strict_outside"] or policy not in labels:
            continue
        k = r["input_key"]
        detail = index[k, r["normalized_candidate"], r["label"]]
        reason = (
            "incomplete"
            if k in missing
            else ("outside" if detail["different_support_form"] else "represented")
        )
        table.writerow(
            [
                policy,
                seed,
                k,
                data[k]["id"],
                r["origin"],
                r["stage"],
                r["normalized_candidate"],
                detail["canonical"],
                reason,
                data[k]["source"],
                r["candidate"],
            ]
        )
    return stream.getvalue()


def check(ledger, publish):
    result, rows_out = compute(ledger, True)
    summary = OUT / "canonical-summary.json"
    data = OUT / "canonical.jsonl.gz"
    detail = OUT / "strict-escapes.tsv"
    expected_table = escape_table(ledger, rows_out, set(result["incomplete_inputs"]))
    if publish:
        require(not (OUT / "SHA256SUMS").exists(), "Already sealed")
        detail.write_text(expected_table)
        write(summary, result)
        publish_rows(data, rows_out)
    require(detail.read_text() == expected_table, "Changed strict pivot index")
    require(result == read(summary) and rows_out == list(rows(data)), "Canonical sensitivity changed")
