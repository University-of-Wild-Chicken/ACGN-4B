#!/usr/bin/env python3
"""Jointly replay the mixed search and both sealed solo arms on three matched seeds."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from audit_pivot32 import canonical, file_hash, read, require, rows, write
import v37_child_audit as child
from v37_child_audit import CHILD, CHILD_ARM, PARENT, PARENT_ARM, apply_vetoes, record
from v37_control_novelty import excluded, independent_flags, key
from v37_next_compare import FRESH, count_runs, estimate, groups_for, ledger, proofs
from v37_next_native import PASS, seal, validate
import v37_next_search as search

ARM = "sft-mix"
MIX = CHILD.parent / ARM
SOLOS = (PARENT_ARM, CHILD_ARM)
ARMS = (*SOLOS, ARM)
CONTRASTS = [(ARM, solo) for solo in SOLOS]
CHILD_SEAL = "5678ae932d61ca2d51c32efb6b3e25f43f965c372cb1f51763b9cbabb3a2a3f1"


def runs():
    return {
        f"{seed}/{arm}": (root, seed, arm)
        for seed in FRESH
        for root, arm in ((PARENT, PARENT_ARM), (CHILD, CHILD_ARM), (MIX, ARM))
    }


def preflight():
    import v37_mix_search as driver
    from safetensors.torch import load_file
    from v37_hard_train import parameter_digest

    validate(CHILD, CHILD_SEAL)
    solo_design, solos = child.preflight()
    prior = read(CHILD / "audit/summary.json")
    require(
        prior["adapters"] == solos
        and prior["parent"] == solo_design["parent"]
        and prior["training_stamp"] == solo_design["training"],
        "Changed solo adapters or lineage",
    )
    require(driver.MIX == MIX and driver.ARM == ARM, "Unexpected mixture study")
    design = driver.registration(MIX)
    require(
        search.schedule(design) == [(s, ARM) for s in FRESH]
        and design["parent_manifests"] == {PARENT_ARM: child.PARENT_SEAL, CHILD_ARM: CHILD_SEAL}
        and design["draws_per_member"] == 2596,
        "Wrong mixture schedule or solo seals",
    )
    entries, stamp = driver.registry(MIX, design)
    digest = entries[ARM]["adapter_sha256"]
    require(
        {a: m["adapter_sha256"] for a, m in entries[ARM]["members"].items()} == solos
        and digest == sha256(canonical(solos)).hexdigest(),
        "Wrong component or composite policy digest",
    )
    tensors = {
        PARENT_ARM: prior["parent"]["tensor_sha256"],
        CHILD_ARM: parameter_digest(
            load_file(CHILD / "training" / CHILD_ARM / "adapter/adapter_model.safetensors", device="cpu")
        ),
    }
    for seed in FRESH:
        folder = MIX / f"seed-{seed}" / ARM
        validate(folder)
        driver.check_protocol(MIX, folder, seed, ARM, entries[ARM], stamp)
        require(
            read(folder / "protocol.json")["model_metadata"]["loaded_tensors"] == tensors,
            "Mixed search loaded different adapter tensors",
        )
    return design, {**solos, ARM: digest}


def previous_vetoes(prior):
    parent = read(PARENT / "audit/summary.json")
    require(
        prior["sources"] == {**parent["sources"], PARENT.name: child.PARENT_SEAL},
        "Incomplete solo veto lineage",
    )
    return child.previous_vetoes(parent) | excluded([CHILD / "audit/pairs.jsonl.gz"])


def joint_ledger(plan):
    import v37_mix_search as driver

    # ledger imports its three policy checks locally. Keep the frozen runner
    # untouched outside this call, including restored dispatch on exceptions.
    with patch.multiple(
        search,
        registration=driver.registration,
        registry=driver.registry,
        check_protocol=driver.check_protocol,
    ):
        return ledger(plan)


def attribute(claims, label, draws, adapters):
    """Attribute a promoted spelling to its own or its nearest ancestral neural draw."""
    policies = {}
    for draw in draws:
        if draw["stage"] != "model":
            continue
        g = draw["generation"]
        a = g["policy_arm"]
        slot = draw["input_key"], draw["ordinal"]
        require(
            slot not in policies and a in SOLOS and g["policy_sha256"] == adapters[a],
            "Duplicate draw or wrong routed policy",
        )
        policies[slot] = a
    require(len(policies) == 5192, "Incomplete mixed policy assignments")
    for (k, _), traces in claims.items():
        if label not in traces:
            continue
        trace = traces[label]
        chain = [trace, *reversed(trace["ancestors"])]
        slot = next((r["slot"] for r in chain if r["stage"] == "model"), None)
        require(slot is None or (k, slot) in policies, "Missing model ancestor")
        trace["model_policy"] = policies.get((k, slot))


def verify_routes(data, claims, adapters):
    import v37_mix_search as driver

    result = {}
    for seed in FRESH:
        label = f"{seed}/{ARM}"
        folder, _ = data[label]
        result[label] = driver.verify_routes(folder, seed)
        require(result[label] == read(folder / "prompt-audit.json")["routes"], "Changed routing receipt")
        attribute(claims, label, rows(folder / "draws.jsonl.gz"), adapters)
    return result


def check_solos(prior, original, novelty, claims, status, metrics, flags):
    """A new failure may remove a key. Every solo record, cost and retained flag must still match."""
    labels = set(child.runs())
    require(set(prior["runs"]) == labels, "Missing solo run")
    old, eligible = {}, set()
    for row in original:
        p = key(row)
        require(
            p not in old and row["arms"] and row["arms"].keys() <= labels, "Duplicate or unknown solo claim"
        )
        old[p] = row["arms"]
        if row["pooled_stress"] in PASS:
            eligible.add(p)
    now = {
        p: {l: t for l, t in traces.items() if l in labels}
        for p, traces in claims.items()
        if traces.keys() & labels
    }
    require(now == old, "Missing, added or changed solo claims")
    require(all(p in eligible or status[p] not in PASS for p in old), "Recredited excluded solo key")

    accepted = {(l, *p) for p in eligible for l in old[p]}
    good, strict = flags
    removed = []
    counts = {l: Counter() for l in labels}
    for row in novelty:
        label = row["label"]
        p = key(row)
        ident = (label, *p)
        require(ident in accepted, "Extra or duplicate solo promotion")
        accepted.remove(ident)
        trace = old[p][label]
        k, n = p
        require(
            trace["candidate"] == row["candidate"] and trace["stage"] == row["stage"],
            "Solo promotion differs from original claim",
        )
        stat = counts[label]
        stat["original"] += 1
        stat["original_clean"] += row["filtered"]
        if status[p] not in PASS:
            removed.append(
                dict(
                    label=label,
                    input_key=k,
                    normalized_candidate=n,
                    outcome=status[p],
                    filtered=row["filtered"],
                    strict=row["strict"],
                    strict_outside=row["strict_outside"],
                )
            )
            continue
        surface = k, row["candidate"]
        require(
            good[surface] == row["filtered"] and strict.get(surface, False) == row["strict"],
            "Solo quality or strict eligibility changed",
        )
        stat["retained"] += 1
        stat["clean"] += row["filtered"]
    require(not accepted, "Missing solo promotion")
    for label, stat in counts.items():
        before, after = prior["runs"][label], metrics[label]
        require(
            all(
                before[f] == after[f]
                for f in ("typed", "typed_repeats", "sat_calls", "wall_s", "cuda_stream_s")
            ),
            "Solo typing or cost changed",
        )
        require(
            before["pairs"] == stat["original"]
            and before["clean"] == stat["original_clean"]
            and after["pairs"] == stat["retained"]
            and after["clean"] == stat["clean"],
            "Solo counts disagree with new vetoes",
        )
    return removed


def compare(folder, native):
    design, registered = preflight()
    prior = read(CHILD / "audit/summary.json")
    veto = previous_vetoes(prior)
    plan = runs()
    inputs, refs, support, data, claims, surfaces, incidents, adapters = joint_ledger(plan)
    require(
        len(inputs) == 409
        and sum(r["origin"] == "alloy4fun" for r in inputs.values()) == 217
        and len(plan) == 9
        and data.keys() == plan.keys()
        and all(t and t.keys() <= plan.keys() for t in claims.values())
        and adapters == registered,
        "Missing inputs, policies or matched runs",
    )
    routes = verify_routes(data, claims, adapters)
    print(f"Verified nine matched ledgers. Replaying {len(surfaces)} spellings.", flush=True)
    status, quality, border = proofs(folder, inputs, refs, claims, surfaces, incidents, native)
    require(status.keys() == claims.keys(), "Missing or extra pooled verdict")
    changes = apply_vetoes(status, veto)
    metrics, curves = count_runs(inputs, data, claims, status, quality)
    require(
        metrics.keys() == plan.keys()
        and all(m["by_input"].keys() == inputs.keys() for m in metrics.values())
        and Counter(c["label"] for c in curves) == Counter(plan.keys()),
        "Missing or duplicate cost, input or run record",
    )
    losses = check_solos(
        prior,
        rows(CHILD / "audit/pairs.jsonl.gz"),
        rows(CHILD / "comparison/novelty.jsonl.gz"),
        claims,
        status,
        metrics,
        independent_flags(folder),
    )
    estimates = estimate(metrics, groups_for(inputs), ARMS, FRESH, CONTRASTS)
    summary = dict(
        runs={label: {k: v for k, v in m.items() if k != "by_input"} for label, m in metrics.items()},
        estimates=estimates,
        adapters=adapters,
        routes=routes,
        model_policy="Current neural proposal, or nearest neural ancestor for a mutation. Null if none.",
        verdicts=dict(Counter(status.values())),
        additional_vetoes=changes,
        new_solo_vetoes=losses,
        borderline=border,
        incidents=len(incidents),
        sources={**prior["sources"], CHILD.name: CHILD_SEAL},
        parent=prior["parent"],
        training_stamp=prior["training_stamp"],
        design_sha256=file_hash(MIX / "design.json"),
        parent_design_sha256=prior["parent_design_sha256"],
        child_design_sha256=prior["design_sha256"],
        run_sha256={label: file_hash(d / "SHA256SUMS") for label, (d, _) in data.items()},
        audit_scripts={
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                Path(__file__).name,
                "v37_mix_search.py",
                "v37_child_audit.py",
                "v37_next_compare.py",
                "v37_control_novelty.py",
                "v37_next_search.py",
                "v37_search_audit.py",
                "v37_law_quality.py",
                "fullmenu406_verify.py",
                "v37_audit_native.py",
            )
        },
    )
    pairs = [
        dict(
            input_key=k,
            id=inputs[k]["id"],
            origin=inputs[k]["origin"],
            normalized_candidate=n,
            outside_full_root_menu=n not in support[k],
            pooled_stress=status[k, n],
            arms=traces,
        )
        for (k, n), traces in sorted(claims.items())
    ]
    attribution = [
        dict(label=label, input_key=k, **dict(v))
        for label, m in metrics.items()
        for k, v in m["by_input"].items()
    ]
    for name, obj in (("pairs", pairs), ("resource-curves", curves), ("per-input", attribution)):
        record(folder, name, obj, native)
    path = folder / "summary.json"
    if native:
        write(path, summary)
    require(canonical(read(path)) == canonical(summary), "Changed joint audit summary")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    out = MIX / "audit"
    if args.native:
        require(not out.exists() and not (MIX / "SHA256SUMS").exists(), "Already audited")
        with TemporaryDirectory(dir=MIX) as tmp:
            folder = Path(tmp) / "audit"
            folder.mkdir()
            compare(folder, True)
            seal(folder)
            folder.rename(out)
    else:
        validate(out)
        compare(out, False)
    print("Verified all nine matched runs", flush=True)


if __name__ == "__main__":
    main()
