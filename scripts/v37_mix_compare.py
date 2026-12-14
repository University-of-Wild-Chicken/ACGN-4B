#!/usr/bin/env python3
"""Compare the SFT mixture with both single policies at the same three search budgets."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from audit_pivot32 import canonical, file_hash, read, require, rows, write
import v37_child_compare as child
from v37_child_audit import ARMS as SOLO, CHILD, PARENT, record
from v37_child_compare import DIRECT, PRIMARY
from v37_control_forms import FORMS, get_panel
import v37_control_novelty as scoring
from v37_costs import measured_run, AXES
from v37_expanded_forms import compare_audit
from v37_next_compare import FRESH, groups_for
from v37_next_native import validate, seal

ARM = "sft-mix"
MIX = CHILD.parent / ARM
AUDIT = MIX / "audit"
OUT = MIX / "comparison"
ARMS = (*SOLO, ARM)
SEAL = "5678ae932d61ca2d51c32efb6b3e25f43f965c372cb1f51763b9cbabb3a2a3f1"
DESC = "strict_descendant_outside"
ANY = "surviving"
CONTRASTS = {f"{ARM} minus {a}": a for a in SOLO}


def paired(sets, inputs, human, seen):
    """Sample whole human parents including unhit ones. Keep matched seeds fixed in each cluster."""
    fields = list(next(iter(sets.values())))
    table = {label: defaultdict(Counter) for label in sets}
    for label, metrics in sets.items():
        for m, pairs in metrics.items():
            for k, _ in pairs:
                counts = table[label][k]
                counts[m] += 1
                if k in human and m in (ANY, PRIMARY, DIRECT, DESC):
                    counts[m + "_humans"] = 1
                    counts[m + "_human_pairs"] += 1
                    if m == PRIMARY:
                        counts["strict_additional_humans"] = int(k not in seen)

    groups = groups_for(inputs)
    out = defaultdict(dict)
    human_fields = [
        m + suffix for m in (ANY, PRIMARY, DIRECT, DESC) for suffix in ("_humans", "_human_pairs")
    ] + ["strict_additional_humans"]
    for clusters, metrics in [(groups[False], fields), (groups[True], human_fields)]:
        n = len(clusters)
        weights = np.random.default_rng(7493).multinomial(n, np.full(n, 1 / n), size=10000)
        arrays = {
            a: np.array(
                [
                    [
                        [sum(table[f"{s}/{a}"][k][m] for k in group) for m in metrics]
                        for group in clusters
                    ]
                    for s in FRESH
                ]
            )
            for a in ARMS
        }
        arrays.update({name: arrays[ARM] - arrays[a] for name, a in CONTRASTS.items()})
        for label, array in arrays.items():
            values = array.sum(axis=1)
            ci = np.percentile(weights @ array.mean(axis=0), [2.5, 97.5], axis=0)
            for j, m in enumerate(metrics):
                out[label][m] = dict(
                    mean=float(values[:, j].mean()),
                    paired95=ci[:, j].tolist(),
                    per_seed=values[:, j].tolist(),
                    parents=n,
                )
    return dict(out)


def union(sets, labels):
    return {m: set.union(*(sets[label][m] for label in labels)) for m in next(iter(sets.values()))}


def pools(sets):
    return {a: union(sets, [f"{s}/{a}" for s in FRESH]) for a in ARMS}


def overlap(pool, human):
    """Combined solos supply a descriptive reference with twice the mixture's budget."""
    out = {}
    mix = pool[ARM]
    references = {a: pool[a] for a in SOLO}
    references["combined_solo"] = union(pool, SOLO)
    for a, other in references.items():
        out[a] = {}
        for m in (ANY, PRIMARY, DIRECT, DESC):
            x, y = mix[m], other[m]
            h = {k for k, _ in x} & human
            g = {k for k, _ in y} & human
            out[a][m] = dict(
                shared=len(x & y),
                mix_only=len(x - y),
                solo_only=len(y - x),
                mix_absent_from_any_solo=len(x - other[ANY]),
                solo_absent_from_any_mix=len(y - mix[ANY]),
                shared_humans=len(h & g),
                mix_only_humans=len(h - g),
                solo_only_humans=len(g - h),
                mix_humans_absent_from_any_solo=len(h - {k for k, _ in other[ANY]}),
            )
    return out


def caps(curves):
    """Strict rewrite counts at the smallest measured endpoint on each resource axis."""
    out = {}
    for axis in AXES:
        cap = min(c["total"][axis] for c in curves)
        values = {c["label"]: sum(cost <= cap for cost, _ in c[PRIMARY][axis]) for c in curves}
        out[axis] = dict(
            cap=cap, per_run=values, means={a: mean(values[f"{s}/{a}"] for s in FRESH) for a in ARMS}
        )
    return out


def check_solos(prior, ledger, veto):
    """Mixture evidence may refute a prior normalized pair, never change or add a solo claim."""

    def index(records):
        out = {}
        for r in records:
            label = r["label"]
            if label.split("/")[1] not in SOLO:
                continue
            ident = (label, *scoring.key(r))
            require(ident not in out, "Duplicate solo promotion")
            # Input coverage by the expanded search can decrease after a pooled veto.
            out[ident] = {k: v for k, v in r.items() if k != "prior_hit"}
        return out

    old, new = index(prior), index(ledger)
    require(new == {k: r for k, r in old.items() if k[1:] not in veto}, "Solo promotions changed")
    return {
        a: dict(
            checked=sum(label.endswith("/" + a) for label, _, _ in new),
            vetoed=sum(label.endswith("/" + a) for label, _, _ in old.keys() - new.keys()),
        )
        for a in SOLO
    }


def mixture_credit(ledger, pairs):
    """Attach the proposing policy or closest model ancestor. Human reaches can be shared."""
    route = {
        (label, *scoring.key(p)): t["model_policy"]
        for p in pairs
        for label, t in p["arms"].items()
        if label.endswith("/" + ARM)
    }
    counts = {f"{s}/{ARM}": {a: Counter() for a in (*SOLO, "unattributed")} for s in FRESH}
    for r in ledger:
        if not r["label"].endswith("/" + ARM):
            continue
        policy = route[(r["label"], *scoring.key(r))]
        require(policy in SOLO or (policy is None and not r["direct"]), "Missing mixture routing")
        r["model_policy"] = policy
        c = counts[r["label"]][policy or "unattributed"]
        for m in (ANY, PRIMARY, DIRECT, DESC):
            c[m] += int(r[m])
    return counts


def normalized(plan, audit, inputs, human, verified, veto):
    sets, ledger, _, inventory = child.strict_claims(audit, plan, inputs)
    seen = {k for k, _ in verified}
    for r in ledger:
        pair = scoring.key(r)
        require(
            pair not in veto and r["outside_hits"] == (pair not in verified),
            "Previously vetoed pair recovered",
        )
        r["prior_hit"] = pair[0] in seen
    recount = check_solos(rows(child.OUT / "novelty.jsonl.gz"), ledger, veto)
    summary = read(audit / "summary.json")
    removed = Counter(d["label"].split("/")[1] for d in summary["new_solo_vetoes"])
    require(all(recount[a]["vetoed"] == removed[a] for a in SOLO), "Different solo veto counts")
    ref = summary["runs"]
    require(set(ref) == set(plan), "Wrong run labels")
    curves, reports = [], {}

    def panels(metrics):
        return {m: scoring.panel(v, human, seen) for m, v in metrics.items()}

    for label, (root, s, a) in plan.items():
        metrics = sets[label]
        counts = reports[label] = panels(metrics)
        require(
            counts[ANY]["pairs"] == ref[label]["pairs"]
            and counts[ANY]["human_inputs"] == ref[label]["human_hits"]
            and counts["filtered"]["pairs"] == ref[label]["clean"]
            and metrics[PRIMARY] == metrics[DIRECT] | metrics[DESC]
            and not metrics[DIRECT] & metrics[DESC],
            "Pair counts or first promotions changed",
        )
        accepted = {p: inputs[p[0]]["origin"] for p in metrics[PRIMARY]}
        trace, total = measured_run(root / f"seed-{s}" / a, accepted)
        require(
            total["slots"] == 5192 + 15576
            and all(
                isclose(total[x], ref[label][x], rel_tol=0.0, abs_tol=1e-5)
                for x in ("wall_s", "sat_calls", "cuda_stream_s")
            ),
            "Resource ledger changed",
        )
        curves.append(dict(label=label, strict_outside=trace, total=total))

    attribution = mixture_credit(ledger, rows(audit / "pairs.jsonl.gz"))
    pool = pools(sets)
    result = dict(
        mix_attribution=attribution,
        inventory=inventory,
        runs=reports,
        paired=paired(sets, inputs, human, seen),
        overlap=overlap(pool, human),
        symbolic_inputs=len(seen),
        symbolic_humans=len(seen & human),
        unions={
            a: panels(dict(**v, strict_never_direct_outside=v[PRIMARY] - v[DIRECT]))
            for a, v in pool.items()
        },
        common_caps=caps(curves),
        solo_recount=recount,
    )
    return result, ledger, curves


def canonical_sets(ledger, keys, complete, supported, observed):
    """Use the first-promotion stage for each key, then let any direct hit own a shared form."""
    sets = {f"{s}/{a}": {m: set() for m in (ANY, PRIMARY, DIRECT, DESC)} for s in FRESH for a in ARMS}
    selected = []
    for r in ledger:
        k, label = r["input_key"], r["label"]
        digest = keys[k, r["candidate"]]
        require(digest and len(digest) == 64, "Missing verified CanDis form")
        if k in complete:
            sets[label][ANY].add((k, digest))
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
    for metrics in sets.values():
        metrics[DESC] = metrics[PRIMARY] - metrics[DIRECT]
    return sets, selected


def candidate_forms(ledger, audit, inputs, human, verified):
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
    # The observed reference uses exactly the surviving CPU spellings. The larger
    # support reference retains all canonicalized spellings, including failed checks.
    todo = {
        (r["input_key"], r["candidate"])
        for r in rows(scoring.GEN / "pairs.jsonl.gz")
        if scoring.key(r) in verified
    }
    observed = defaultdict(set)
    for path in sorted(scoring.GEN.glob("shards/*/audit/bounded.jsonl.gz")):
        for r in rows(path):
            k = r["input_key"]
            entry = k, r["candidate"]
            if entry in todo:
                digest = r["scope3"]["candidate_canonical"]
                require(digest and digest in supported[k], "Unaccounted symbolic form")
                observed[k].add(digest)
                todo.remove(entry)
    require(not todo, "Incomplete symbolic replay")
    sets, selected = canonical_sets(ledger, keys, complete, supported, observed)
    prior = {(r["label"], *scoring.key(r)): r for r in rows(child.OUT / "canonical.jsonl.gz")}
    for r in selected:
        if r["label"].split("/")[1] in SOLO:
            old = prior[(r["label"], *scoring.key(r))]
            require(
                all(old[m] == r[m] for m in ("canonical", "different_support_form", "stage")),
                "Changed solo canonical attribution",
            )
    reports, unions = get_panel(selected, ARMS, human)
    bands = paired(sets, complete, human & complete.keys(), set())
    effects = {
        a: dict(
            strict_forms=d[PRIMARY],
            strict_direct_forms=d[DIRECT],
            strict_descendant_forms=d[DESC],
            strict_form_humans=d[PRIMARY + "_humans"],
        )
        for a, d in bands.items()
    }
    pool = pools(sets)
    for a, v in pool.items():
        v[DESC] = v[PRIMARY] - v[DIRECT]
        require(
            len(v[PRIMARY]) == unions[a]["support"]["canonical"]["unique"]
            and len(v[DESC]) == unions[a]["support"]["descendants_only"]["unique"],
            "Wrong canonical union",
        )
    result = dict(
        eligible=len(complete),
        human_eligible=len(human & complete.keys()),
        shared_spelling_replay=shared,
        incomplete_inputs=sorted(inputs.keys() - complete.keys()),
        runs=reports,
        unions=unions,
        paired=effects,
        overlap=overlap(pool, human),
    )
    return result, selected


def references():
    """Bind the exact studies, including failures outside the nine current ledgers."""
    from v37_child_audit import VETO_STUDIES
    from v37_mix_search import MIX as root, ARM as name, registration
    import v37_mix_audit as replay

    require((root, name, tuple(replay.ARMS)) == (MIX, ARM, ARMS), "Changed study or arms")
    plan = replay.runs()
    spec = registration(MIX)
    require(
        plan == {**child.runs(), **{f"{s}/{ARM}": (MIX, s, ARM) for s in FRESH}}
        and spec["seeds"] == list(FRESH)
        and spec["draws_per_seed_arm"] == 5192
        and spec["mutation_slots_per_seed_arm"] == 15576,
        "Unmatched policies or seeds",
    )
    pins = {**child.PINS, CHILD.name: SEAL}
    for name, pin in pins.items():
        validate(CHILD.parent / name, pin)
    validate(AUDIT)
    require(
        read(AUDIT / "summary.json")["design_sha256"] == file_hash(MIX / "design.json"),
        "Different mixture audit design",
    )
    sources = [AUDIT]
    for folder, s, a in plan.values():
        if a == ARM:
            run = folder / f"seed-{s}" / a
            validate(run)
            sources.append(run)
    paths = [audit / "pairs.jsonl.gz" for audit in (AUDIT, child.AUDIT, PARENT / "audit")]
    prior = read(child.AUDIT / "summary.json")["sources"]
    for study in VETO_STUDIES:
        if study.name not in pins:
            validate(study, prior[study.name])
        paths.append(
            study
            / ("pairs.jsonl.gz" if study in (scoring.GEN, scoring.ORIGINAL) else "audit/pairs.jsonl.gz")
        )
    veto = scoring.excluded(paths)
    verified = {
        scoring.key(r) for r in rows(scoring.GEN / "pairs.jsonl.gz") if scoring.key(r) not in veto
    }
    return plan, sources, verified, veto


def compare(folder, publish):
    plan, sources, verified, veto = references()
    inputs, human = child.cohort()
    result, ledger, curves = normalized(plan, AUDIT, inputs, human, verified, veto)
    result.update(
        design_sha256=file_hash(MIX / "design.json"),
        script_sha256=file_hash(Path(__file__)),
        sources={str(p.relative_to(MIX)): file_hash(p / "SHA256SUMS") for p in sources},
        reference_manifests={**child.PINS, CHILD.name: SEAL},
        seeds=list(FRESH),
        bootstrap=dict(
            unit="human parent",
            seed=7493,
            resamples=10000,
            method="Paired percentile intervals on mean per-seed counts, seeds held fixed.",
        ),
        overlap_reference="Combined solos pool six runs for descriptive overlap with three mixture runs.",
    )
    forms, selected = candidate_forms(ledger, AUDIT, inputs, human, verified)
    tsv = child.escape_table(inputs, ledger, selected, set(forms["incomplete_inputs"]))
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
    for label in CONTRASTS:
        print(label, result["paired"][label][PRIMARY], forms["paired"][label]["strict_forms"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.publish:
        require(not OUT.exists() and not (MIX / "SHA256SUMS").exists(), "Already published")
        with TemporaryDirectory(dir=MIX) as tmp:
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
