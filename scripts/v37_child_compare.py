#!/usr/bin/env python3
"""Strict discoveries after continuing a sealed SFT adapter. Use the original symbolic inventory."""

import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from audit_pivot32 import canonical, file_hash, read, require, rows, write
from v37_audit_native import schedule
from v37_child_audit import ARMS, PARENT_ARM, CHILD_ARM, CONTRAST, runs, record
from v37_child_train import PARENT, CHILD, PINS, check_design
from v37_control_forms import FORMS, get_panel, count
import v37_control_novelty as scoring
from v37_costs import measured_run, AXES
from v37_expanded_forms import compare_audit
from v37_next_compare import FRESH, STUDY
from v37_next_native import PASS, validate, seal

AUDIT = CHILD / "audit"
OUT = CHILD / "comparison"
PRIMARY = "strict_outside"
DIRECT = "strict_direct_outside"
DELTA = " minus ".join(CONTRAST)


def cohort():
    keys = {r["input_key"] for r in read(STUDY / "handoff.json")["allocation"]}
    inputs = {k: r for k, r in schedule().items() if k in keys}
    human = {k for k, r in inputs.items() if r["origin"] == "alloy4fun"}
    require(len(keys) == len(inputs) == 409 and len(human) == 217, "Wrong residual handoff")
    return inputs, human


def overlap(pool):
    output = {}
    for m in ("surviving", "filtered", PRIMARY, DIRECT):
        x, y = (pool[a][m] for a in CONTRAST)
        output[m] = dict(
            shared=len(x & y),
            child_only=len(x - y),
            parent_only=len(y - x),
            child_absent_from_any_parent=len(x - pool[PARENT_ARM]["surviving"]),
            parent_absent_from_any_child=len(y - pool[CHILD_ARM]["surviving"]),
        )
    return output


def paired(sets, inputs, human, seen):
    """Keep unhit inputs and all three seeds inside each bootstrap cluster."""
    table = {label: defaultdict(Counter) for label in sets}
    for label, metrics in sets.items():
        for m, pairs in metrics.items():
            for k, _ in pairs:
                c = table[label][k]
                c[m] += 1
                if k in human and m in (PRIMARY, DIRECT):
                    c[m + "_humans"] = 1
                    if m == PRIMARY:
                        c["strict_additional_humans"] = int(k not in seen)
                    else:
                        c["strict_direct_outside_human_pairs"] += 1
    return scoring.intervals(inputs, table, ARMS, [CONTRAST])


def strict_claims(audit, plan, inputs):
    original, generated, possible, inventory = scoring.inventory(inputs)
    prior = read(scoring.OUT / "summary.json")
    require(
        inventory == prior["inventory"] and inventory["conservative"] == 162918,
        "Expanded symbolic support changed",
    )
    # Joint replay already enforces all historical vetoes. Apply any additional
    # failures symmetrically to the CPU hit set used for input coverage.
    pairs = list(rows(audit / "pairs.jsonl.gz"))
    veto = scoring.excluded(
        [audit / "pairs.jsonl.gz", PARENT / "audit/pairs.jsonl.gz", scoring.GEN / "pairs.jsonl.gz"]
    )
    verified = {
        scoring.key(p) for p in rows(scoring.GEN / "pairs.jsonl.gz") if scoring.key(p) not in veto
    }
    require(verified <= generated and verified <= possible, "Unaccounted control discoveries")
    seen = {k for k, _ in verified}
    good, clean = scoring.independent_flags(audit)
    fields = scoring.classifications(None, False, False, False, set(), set(), set(), set()).keys()
    sets = {label: {m: set() for m in fields} for label in plan}
    ledger = []
    for p in pairs:
        if p["pooled_stress"] not in PASS:
            continue
        k, n = pair = scoring.key(p)
        require(
            pair not in veto
            and p["outside_full_root_menu"] == (pair not in original)
            and inputs[k]["origin"] == p["origin"],
            "Inconsistent claim or stress result",
        )
        for label, t in p["arms"].items():
            identity = k, t["candidate"]
            flags = scoring.classifications(
                pair,
                t["stage"] == "model",
                good[identity],
                clean.get(identity, False),
                verified,
                generated,
                possible,
                original,
            )
            require(pair not in sets[label]["surviving"], "Duplicate normalized claim")
            for m, active in flags.items():
                if active:
                    sets[label][m].add(pair)
            ledger.append(
                dict(
                    input_key=k,
                    normalized_candidate=n,
                    label=label,
                    origin=p["origin"],
                    stage=t["stage"],
                    candidate=t["candidate"],
                    original_menu=pair in original,
                    generated=pair in generated,
                    possible=pair in possible,
                    prior_hit=k in seen,
                    ancestors=t["ancestors"],
                    **flags,
                )
            )
    return sets, ledger, seen, inventory


def parent_check(ledger, audit):
    """Replaying the evaluated parent can drop a newly refuted key but cannot create one."""

    def indexed(records):
        return {
            (r["label"], *scoring.key(r)): r for r in records if r["label"].endswith("/" + PARENT_ARM)
        }

    old = indexed(rows(scoring.OUT / "novelty.jsonl.gz"))
    new = indexed(ledger)
    veto = scoring.excluded([audit / "pairs.jsonl.gz"])
    require(set(new) == {p for p in old if p[1:] not in veto}, "Missing or new parent promotion")
    for p, r in new.items():
        require(
            all(
                r[m] == old[p][m]
                for m in ("candidate", "stage", "filtered", "strict", "outside_support", PRIMARY, DIRECT)
            ),
            "Parent spelling or strict eligibility changed",
        )
    return dict(parent_keys_checked=len(new), new_vetoes=len(old) - len(new))


def caps(curves):
    by_label = {r["label"]: r for r in curves}
    results = {}
    for axis in AXES:
        cap = min(r["total"][axis] for r in curves)
        values = {label: sum(x <= cap for x, _ in r[PRIMARY][axis]) for label, r in by_label.items()}
        results[axis] = dict(
            cap=cap, per_run=values, means={a: mean(values[f"{s}/{a}"] for s in FRESH) for a in ARMS}
        )
    return results


def normalized(plan, audit, inputs, human):
    sets, ledger, seen, inventory = strict_claims(audit, plan, inputs)
    ref = read(audit / "summary.json")
    curves = []
    reports = {}

    def panels(metrics):
        return {m: scoring.panel(v, human, seen) for m, v in metrics.items()}

    for label, (root, s, a) in plan.items():
        metrics = sets[label]
        require(
            len(metrics["surviving"]) == ref["runs"][label]["pairs"]
            and len(metrics["filtered"]) == ref["runs"][label]["clean"]
            and metrics[PRIMARY] == metrics[DIRECT] | metrics["strict_descendant_outside"]
            and not metrics[DIRECT] & metrics["strict_descendant_outside"],
            "Pair counts or attribution changed",
        )
        reports[label] = panels(metrics)
        accepted = {p: inputs[p[0]]["origin"] for p in metrics[PRIMARY]}
        trace, total = measured_run(root / f"seed-{s}" / a, accepted)
        curves.append(dict(label=label, strict_outside=trace, total=total))
    pool = {
        a: {m: set.union(*(sets[f"{s}/{a}"][m] for s in FRESH)) for m in next(iter(sets.values()))}
        for a in ARMS
    }
    result = dict(
        inventory=inventory,
        runs=reports,
        paired=paired(sets, inputs, human, seen),
        overlap=overlap(pool),
        symbolic_inputs=len(seen),
        symbolic_humans=len(seen & human),
        unions={
            a: panels(dict(**v, strict_never_direct_outside=v[PRIMARY] - v[DIRECT]))
            for a, v in pool.items()
        },
        common_caps=caps(curves),
        parent_recount=parent_check(ledger, audit),
    )
    return result, ledger, curves


def candidate_forms(ledger, audit, inputs, human):
    """Collapse strict discoveries to candidate forms and omit incomplete symbolic inventories."""
    forms = {r["input_key"]: r for r in rows(FORMS / "forms.jsonl.gz")}
    complete = {k: r for k, r in inputs.items() if forms[k]["complete"]}
    require(
        inputs.keys() == forms.keys()
        and all(r["id"] == forms[k]["id"] for k, r in inputs.items())
        and len(complete) == 332
        and len(human & complete.keys()) == 174,
        "Wrong complete-inventory cohort",
    )
    supported = {k: set(r["canonical_keys"]) for k, r in forms.items()}
    shared = compare_audit(FORMS, audit)
    require(
        not shared["failures"] and shared.get("matched", 0) == shared["shared"], "Canonical disagreement"
    )
    keys = {
        (r["input_key"], r["candidate"]): r["scope3"].get("candidate_canonical")
        for r in rows(audit / "bounded.jsonl.gz")
    }
    observed = defaultdict(set)
    todo = {
        (d["input_key"], d["candidate"])
        for d in rows(scoring.GEN / "pairs.jsonl.gz")
        if d["pooled_stress"] in PASS
    }
    for path in sorted(scoring.GEN.glob("shards/*/audit/bounded.jsonl.gz")):
        for r in rows(path):
            k = r["input_key"]
            if (k, r["candidate"]) in todo:
                digest = r["scope3"]["candidate_canonical"]
                require(digest and digest in supported[k], "Unaccounted symbolic form")
                observed[k].add(digest)
                todo.remove((k, r["candidate"]))
    require(not todo, "Incomplete symbolic reference")
    selected = []
    all_forms = defaultdict(set)
    sets = {f"{s}/{a}": {PRIMARY: set(), DIRECT: set()} for s in FRESH for a in ARMS}
    for r in ledger:
        k = r["input_key"]
        digest = keys[k, r["candidate"]]
        require(digest and len(digest) == 64, "Unresolved candidate form")
        label = r["label"]
        all_forms[label.split("/")[1]].add((k, digest))
        if r[PRIMARY]:
            outside = k in complete and digest not in supported[k]
            selected.append(
                dict(
                    input_key=k,
                    normalized_candidate=r["normalized_candidate"],
                    label=label,
                    canonical=digest,
                    origin=r["origin"],
                    stage=r["stage"],
                    different_verified_form=digest not in observed[k],
                    different_support_form=outside,
                )
            )
            if outside:
                sets[label][PRIMARY].add((k, digest))
                if r[DIRECT]:
                    sets[label][DIRECT].add((k, digest))
    reports, unions = get_panel(selected, ARMS, human)
    bands = paired(sets, complete, human & complete.keys(), set())
    effects = {a: dict(strict_forms=d[PRIMARY], strict_direct_forms=d[DIRECT]) for a, d in bands.items()}
    pool = {a: set.union(*(sets[f"{s}/{a}"][PRIMARY] for s in FRESH)) for a in ARMS}
    result = dict(
        eligible=len(complete),
        human_eligible=len(human & complete.keys()),
        shared_spelling_replay=shared,
        incomplete_inputs=sorted(inputs.keys() - complete.keys()),
        runs=reports,
        unions=unions,
        paired=effects,
        shared=count(pool[CHILD_ARM] & pool[PARENT_ARM], human),
        child_absent_from_any_parent=count(pool[CHILD_ARM] - all_forms[PARENT_ARM], human),
        parent_absent_from_any_child=count(pool[PARENT_ARM] - all_forms[CHILD_ARM], human),
    )
    return result, selected


def escape_table(inputs, ledger, selected, missing):
    out = StringIO()
    table = csv.writer(out, delimiter="\t", lineterminator="\n")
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
    for r, f in zip((r for r in ledger if r[PRIMARY]), selected, strict=True):
        require(r["label"] == f["label"] and scoring.key(r) == scoring.key(f), "Mismatched spelling")
        seed, a = r["label"].split("/")
        k = r["input_key"]
        status = (
            "incomplete" if k in missing else "outside" if f["different_support_form"] else "represented"
        )
        table.writerow(
            [
                a,
                seed,
                k,
                inputs[k]["id"],
                r["origin"],
                r["stage"],
                r["normalized_candidate"],
                f["canonical"],
                status,
                inputs[k]["source"],
                r["candidate"],
            ]
        )
    return out.getvalue()


def compare(folder, publish):
    check_design()
    for name, pin in PINS.items():
        validate(PARENT.parent / name, pin)
    sources = [CHILD / "training" / CHILD_ARM, CHILD / "training-audit", AUDIT]
    for path in sources:
        validate(path)
    inputs, human = cohort()
    result, ledger, curves = normalized(runs(), AUDIT, inputs, human)
    result.update(
        design_sha256=file_hash(CHILD / "design.json"),
        script_sha256=file_hash(Path(__file__)),
        sources={str(p.relative_to(CHILD)): file_hash(p / "SHA256SUMS") for p in sources},
    )
    forms, selected = candidate_forms(ledger, AUDIT, inputs, human)
    tsv = escape_table(inputs, ledger, selected, set(forms["incomplete_inputs"]))
    for name, obj in (("novelty", ledger), ("resource-curves", curves), ("canonical", selected)):
        record(folder, name, obj, publish)
    table = folder / "strict-escapes.tsv"
    if publish:
        table.write_text(tsv)
    require(table.read_bytes() == tsv.encode(), "Changed escape table")
    for name, obj in (("summary", result), ("canonical-summary", forms)):
        path = folder / (name + ".json")
        if publish:
            write(path, obj)
        require(canonical(read(path)) == canonical(obj), f"Changed {name}")
    print(DELTA, result["paired"][DELTA][PRIMARY], forms["paired"][DELTA]["strict_forms"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--publish", action="store_true")
    args = p.parse_args()
    if args.publish:
        require(not OUT.exists() and not (CHILD / "SHA256SUMS").exists(), "Already published")
        with TemporaryDirectory(dir=CHILD) as tmp:
            folder = Path(tmp) / OUT.name
            folder.mkdir()
            compare(folder, True)
            seal(folder)
            folder.rename(OUT)
    else:
        validate(OUT)
        compare(OUT, False)


if __name__ == "__main__":
    main()
