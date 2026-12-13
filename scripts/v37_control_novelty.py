"""Classify replayed normalized pairs against actual and possible symbolic proposals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from audit_pivot32 import canonical, ROOT, file_hash, read, require, rows, write
from v37_audit_native import publish_rows, schedule
from v37_costs import measured_run
from v37_next_compare import HARD, STUDY, ORIGINAL, FRESH, groups_for
from v37_next_native import PASS, validate, seal
from v37_robustness import boolean_only, contains

OUT = HARD.parent / "followup-controls"
DESIGN = "809c2e12432f23161b8d7032cf988e615196cab9e83273fb79245e8283be6148"
GEN = HARD.parent / "expanded-control"
SUPPORT = HARD.parent / "expanded-support"
SFT = HARD.parent / "sft-only"
PRIOR = ("untuned", "rloo-all", "hard-a", "hard-b")


def key(row):
    return row["input_key"], row["normalized_candidate"]


def strict_quality(source, target):
    return (
        not (contains(source, target) or contains(target, source))
        and boolean_only(source, target) is False
    )


def inventory(inputs):
    from v37_expanded_support import compare_control

    coverage = compare_control(SUPPORT, GEN)
    menu = {
        d["input_key"]: set(d["keys"].values()) - {None}
        for d in rows(STUDY / "menus/menus.jsonl.gz")
        if d["input_key"] in inputs
    }
    full, roots = set(), set()
    registered = set()
    for d in rows(SUPPORT / "support.jsonl.gz"):
        k = d["input_key"]
        require(k not in registered and menu[k] == set(d["original_menu"]), "Missing original menu")
        registered.add(k)
        require(
            set(d["keys"])
            == set().union(*[d[t] for t in ("roots", "descendants", "fallback", "original_menu")]),
            "Incomplete symbolic support",
        )
        full.update((k, n) for n in d["keys"])
        roots.update((k, n) for n in d["roots"])
    require(registered == set(inputs) == set(menu), "Coverage does not span the complete handoff")
    generated = set()
    for d in rows(GEN / "generated.jsonl.gz"):
        if d["normalized_candidate"] is not None:
            require(
                d["input_key"] in registered and (not d["attempted"] or key(d) in full),
                "Actual symbolic attempt escaped the conservative support",
            )
            generated.add(key(d))
    original = {(k, n) for k, group in menu.items() for n in group}
    require(roots <= generated, "Missing source expansions")
    coverage.update(
        original=len(original),
        expanded_roots=len(roots),
        possible=len(full),
        generated_keys=len(generated),
        queued_only=len(generated - full),
        conservative=len(full | generated),
    )
    return original, generated, full, coverage


def classifications(p, direct, nontrivial, strict, verified, actual, possible, original):
    """A new spelling on the same input cannot earn novelty for a previously covered key."""
    require(not strict or nontrivial, "A strict spelling must first pass the quality filter")
    unseen = p not in actual and p not in original
    novel = unseen and p not in possible
    return dict(
        surviving=True,
        direct=direct,
        filtered=nontrivial,
        strict=strict,
        outside_hits=p not in verified,
        outside_generated=unseen,
        outside_support=novel,
        filtered_outside=nontrivial and novel,
        strict_outside=strict and novel,
        strict_direct_outside=strict and novel and direct,
        strict_descendant_outside=strict and novel and not direct,
    )


def excluded(paths):
    return {key(r) for path in paths for r in rows(path) if r["pooled_stress"] not in PASS}


def independent_flags(audit):
    accepted = {
        (q["input_key"], q["candidate"]): q["nontrivial"] for q in rows(audit / "quality.jsonl.gz")
    }
    strict = {}
    for row in rows(audit / "stress.jsonl.gz"):
        idx = row["input_key"], row["candidate"]
        if accepted.get(idx):
            strict[idx] = strict_quality(row["source_tree"], row["candidate_tree"])
    require(set(strict) == {k for k, v in accepted.items() if v}, "Missing Z3-qualified term")
    return accepted, strict


def symbolic_flags():
    strict = set()
    for f in sorted(GEN.glob("shards/*/audit/stress.jsonl.gz")):
        for r in rows(f):
            if strict_quality(r["source_tree"], r["candidate_tree"]):
                strict.add((r["input_key"], r["candidate"]))
    require(list(GEN.glob("shards/*/audit/stress.jsonl.gz")), "Missing expanded replay trees")
    return strict


def panel(values, human, symbolic_inputs):
    keys = {p[0] for p in values}
    return dict(
        pairs=len(values),
        inputs=len(keys),
        human_inputs=len(keys & human),
        human_pairs=sum(k in human for k, n in values),
        beyond_hits=len(keys - symbolic_inputs),
        human_beyond_hits=len((keys & human) - symbolic_inputs),
    )


def intervals(inputs, table, arms, contrasts):
    groups = groups_for(inputs)
    out = defaultdict(dict)
    for human, fields in [
        (
            False,
            [
                "filtered",
                "strict",
                "outside_support",
                "filtered_outside",
                "strict_outside",
                "strict_direct_outside",
            ],
        ),
        (
            True,
            [
                "strict_outside_humans",
                "strict_direct_outside_humans",
                "strict_direct_outside_human_pairs",
                "strict_additional_humans",
            ],
        ),
    ]:
        clusters = groups[human]
        n = len(clusters)
        weights = np.random.default_rng(7493).multinomial(n, np.full(n, 1 / n), size=10000)
        by_arm = {
            arm: np.array(
                [
                    [
                        [sum(table[f"{s}/{arm}"][k][m] for k in group) for m in fields]
                        for group in clusters
                    ]
                    for s in FRESH
                ]
            )
            for arm in arms
        }
        for name, a in list(by_arm.items()) + [
            (f"{a} minus {b}", by_arm[a] - by_arm[b]) for a, b in contrasts
        ]:
            samples = weights @ a.mean(axis=0)
            for j, field in enumerate(fields):
                out[name][field] = dict(
                    per_seed=a[:, :, j].sum(axis=1).tolist(),
                    mean=float(a[:, :, j].sum(axis=1).mean()),
                    paired95=np.percentile(samples[:, j], [2.5, 97.5]).tolist(),
                    parents=n,
                )
    return dict(out)


def calculate(include_sft, curves=False):
    design = read(OUT / "design.json")
    require(
        file_hash(OUT / "design.json") == DESIGN
        and all(file_hash(ROOT / p) == h for p, h in design["references"].items()),
        "Changed follow-up design or dependencies",
    )
    study = SFT if include_sft else HARD
    audit = study / "audit"
    arms = (*PRIOR, "sft-only") if include_sft else PRIOR
    labels = [f"{s}/{a}" for s in FRESH for a in arms]
    contrasts = [tuple(d.split(" minus ")) for d in design["contrasts"]] if include_sft else []
    archives = [
        HARD,
        STUDY,
        ORIGINAL,
        GEN,
        SUPPORT,
        HARD.parent / "untuned-residual",
        HARD.parent / "diagnostic-feedback",
    ]
    if include_sft:
        archives.append(SFT)
    for folder in archives:
        validate(folder)
    keys = {r["input_key"] for r in read(STUDY / "handoff.json")["allocation"]}
    inputs = {k: r for k, r in schedule().items() if k in keys}
    human = {k for k, r in inputs.items() if r["origin"] == "alloy4fun"}
    require(len(human) == 217 and len(inputs) == 409, "Changed residual")
    original, generated, possible, cov = inventory(inputs)
    veto = excluded(
        [
            d / ("pairs.jsonl.gz" if d in (ORIGINAL, GEN) else "audit/pairs.jsonl.gz")
            for d in archives
            if d not in (STUDY, SUPPORT)
        ]
    )
    controls = list(rows(GEN / "pairs.jsonl.gz"))
    verified = {key(d) for d in controls if key(d) not in veto}
    filtered = {key(d) for d in controls if d["nontrivial"] and key(d) in verified}
    ok = symbolic_flags()
    symbolic_strict = {
        key(d) for d in controls if key(d) in filtered and (d["input_key"], d["candidate"]) in ok
    }
    require(verified <= generated and verified <= possible, "Unaccounted control discoveries")
    seen = {k for k, _ in verified}
    good, clean = independent_flags(audit)
    table = {label: defaultdict(Counter) for label in labels}
    metrics = list(classifications(None, False, False, False, set(), set(), set(), set()))
    sets = {label: {m: set() for m in metrics} for label in labels}
    records = []
    removals = Counter()
    for p in rows(audit / "pairs.jsonl.gz"):
        k, n = pair = key(p)
        if p["pooled_stress"] not in PASS:
            continue
        for label, t in p["arms"].items():
            if label not in table:
                continue
            if pair in veto:
                removals[label] += 1
                continue
            identity = k, t["candidate"]
            direct = t["stage"] == "model"
            require(
                p["outside_full_root_menu"] == (pair not in original), "Full-root membership changed"
            )
            flags = classifications(
                pair,
                direct,
                good[identity],
                clean.get(identity, False),
                verified,
                generated,
                possible,
                original,
            )
            cnt = table[label][k]
            for m, active in flags.items():
                if active:
                    require(pair not in sets[label][m], "Duplicate normalized claim in one run")
                    sets[label][m].add(pair)
                    cnt[m] += 1
            if k in human and flags["strict_outside"]:
                cnt["strict_outside_humans"] = 1
                cnt["strict_additional_humans"] = int(k not in seen)
                if direct:
                    cnt["strict_direct_outside_humans"] = 1
                    cnt["strict_direct_outside_human_pairs"] += 1
            records.append(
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
    ref = read(audit / "summary.json")["runs"]
    by_run, unions, resource = {}, {}, []
    for label, values in sets.items():
        require(len(values["surviving"]) + removals[label] == ref[label]["pairs"], "Missing run keys")
        by_run[label] = {m: panel(v, human, seen) for m, v in values.items()}
        if curves:
            s, arm = label.split("/")
            folder = (SFT if arm == "sft-only" else HARD) / ("seed-" + s) / arm
            accepted = {p: inputs[p[0]]["origin"] for p in values["strict_outside"]}
            trace, costs = measured_run(folder, accepted)
            resource.append(dict(label=label, strict_outside=trace, total=costs))
    pool = {a: {m: set.union(*(sets[f"{s}/{a}"][m] for s in FRESH)) for m in metrics} for a in arms}
    for a, vals in pool.items():
        unions[a] = {m: panel(v, human, seen) for m, v in vals.items()}
        unions[a]["strict_never_direct_outside"] = panel(
            vals["strict_outside"] - vals["strict_direct_outside"], human, seen
        )
    overlaps = {}
    for a, b in contrasts:
        overlaps[f"{a} vs {b}"] = {}
        for m in ("surviving", "filtered", "strict_outside", "strict_direct_outside"):
            x, y = pool[a][m], pool[b][m]
            overlaps[f"{a} vs {b}"][m] = dict(
                shared=len(x & y),
                first_only=len(x - y),
                second_only=len(y - x),
                first_absent_from_any_second_hit=len(x - pool[b]["surviving"]),
            )
    result = dict(
        parents={p.name: file_hash(p / "SHA256SUMS") for p in archives},
        adapters=read(audit / "summary.json")["adapters"],
        script_sha256=file_hash(Path(__file__)),
        inventory=cov,
        symbolic={
            name: panel(pairs, human, set(inputs))
            for name, pairs in (
                ("surviving", verified),
                ("filtered", filtered),
                ("strict", symbolic_strict),
            )
        },
        additional_vetoes=dict(removals),
        runs=by_run,
        unions=unions,
        overlaps=overlaps,
        paired=intervals(inputs, table, arms, contrasts),
    )
    return result, records, resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-only", action="store_true", help="Read-only Arm B preview before SFT completes"
    )
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    require(not (args.reference_only and args.publish), "Cannot publish an incomplete comparison")
    summary, ledger, curves = calculate(not args.reference_only, not args.reference_only)
    if not args.reference_only:
        from v37_control_forms import check

        check(ledger, args.publish)
    if args.publish:
        require(not (OUT / "SHA256SUMS").exists() and (OUT / "README.md").is_file(), "Invalid output")
        publish_rows(OUT / "novelty.jsonl.gz", ledger)
        publish_rows(OUT / "resource-curves.jsonl.gz", curves)
        write(OUT / "summary.json", summary)
        seal(OUT)
    if not args.reference_only:
        validate(OUT)
        require(
            read(OUT / "summary.json") == summary
            and list(rows(OUT / "novelty.jsonl.gz")) == ledger
            and canonical(list(rows(OUT / "resource-curves.jsonl.gz"))) == canonical(curves),
            "Changed follow-up",
        )
    print(summary["symbolic"])
    print(summary["unions"]["hard-b"])


if __name__ == "__main__":
    main()
