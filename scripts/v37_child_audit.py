"""Replay the identical SFT parent and its 706-update child at the three matched search seeds."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_pivot32 import canonical, file_hash, read, require, rows, write
from v37_audit_native import publish_rows
from v37_control_novelty import GEN, excluded
from v37_next_compare import FRESH, HARD, ORIGINAL, count_runs, estimate, groups_for, ledger, proofs
from v37_next_native import PASS, seal, validate
import v37_next_search as search

PARENT_ARM, CHILD_ARM = ARMS = ("sft-only", "sft-rlvr")
PARENT, CHILD = (HARD.parent / name for name in ARMS)
PARENT_SEAL = "d86e8b5b3639793ad315d3ae9c57ed2fec9eaa972ca8580744125fb0673808fc"
VETO_STUDIES = (GEN, ORIGINAL, HARD, HARD.parent / "diagnostic-feedback", HARD.parent / "untuned-residual")
CONTRAST = (CHILD_ARM, PARENT_ARM)


def runs():
    return {
        f"{seed}/{arm}": (root, seed, arm)
        for seed in FRESH
        for root, arm in ((PARENT, PARENT_ARM), (CHILD, CHILD_ARM))
    }


def check_lineage(design, parent, child, receipt):
    """The original Hard B digest is distinct from the SFT replica actually evaluated."""
    require(
        design["parent"] == child["parent"] == receipt
        and receipt["study_sha256"] == PARENT_SEAL
        and parent["adapter_sha256"] == receipt["adapter_sha256"]
        and parent["adapter_config_sha256"] == receipt["adapter_config_sha256"]
        and parent["rest_adapter_sha256"]
        == receipt["tensor_sha256"]
        == child["info"]["initial_adapter"]["sha256"]
        and child["info"]["initial_adapter"]["all_B_zero"] is False
        and parent["replica"] is True
        and parent["original_rest_adapter_sha256"] != receipt["tensor_sha256"],
        "Child must start from the exact evaluated SFT replica",
    )
    require(
        parent["complete"]
        and parent["arm"] == PARENT_ARM
        and parent["algorithm"] == "SFT"
        and parent["groups"] == 0
        and parent["updates"] == 2732
        and parent["rest_examples"] == 10926
        and child["complete"]
        and child["arm"] == CHILD_ARM
        and child["updates"] == child["groups"] == child["steps"] == 706
        and child["draws"] == 5648
        and child.get("rest_updates", 0) == child.get("rest_examples", 0) == 0
        and child["base_revision"] == parent["base_revision"]
        and child["base_receipt_sha256"] == parent["base_receipt_sha256"]
        and child["adapter_sha256"] != parent["adapter_sha256"],
        "Wrong parent or child training schedule",
    )


def preflight():
    from safetensors.torch import load_file
    import v37_child_train as trainer
    from v37_hard_train import parameter_digest

    require(trainer.CHILD == CHILD and trainer.PARENT == PARENT, "Unexpected studies")
    validate(PARENT, PARENT_SEAL)
    design = trainer.check_design()
    report, entries = {}, {}
    for study, arm in ((PARENT, PARENT_ARM), (CHILD, CHILD_ARM)):
        spec = search.registration(study)
        require(study == PARENT or spec == design, "Child design changed")
        require(search.schedule(spec) == [(s, arm) for s in FRESH], "Different arm or seeds")
        stage = study / "training" / arm
        validate(stage)
        report[arm] = read(stage / "report.json")
        policies, stamp = search.registry(study, spec)
        entry = entries[arm] = policies[arm]
        require(search.ROOT / entry["adapter"] == stage / "adapter", "Policy from another stage")
        for seed in FRESH:
            folder = study / f"seed-{seed}" / arm
            validate(folder)
            search.check_protocol(study, folder, seed, arm, entry, stamp)
    source = PARENT / "training" / PARENT_ARM
    weights = source / "adapter/adapter_model.safetensors"
    receipt = dict(
        study_sha256=file_hash(PARENT / "SHA256SUMS"),
        training_sha256=file_hash(source / "SHA256SUMS"),
        training_report_sha256=file_hash(source / "report.json"),
        adapter_sha256=file_hash(weights),
        adapter_config_sha256=file_hash(source / "adapter/adapter_config.json"),
        tensor_sha256=parameter_digest(load_file(weights, device="cpu")),
    )
    check_lineage(design, report[PARENT_ARM], report[CHILD_ARM], receipt)
    return design, {arm: entry["adapter_sha256"] for arm, entry in entries.items()}


def previous_vetoes(prior):
    """Retain every previous failed normalized key, including other arms and seeds."""
    require(set(prior["sources"]) == {s.name for s in VETO_STUDIES}, "Prior veto coverage changed")
    paths = [PARENT / "audit/pairs.jsonl.gz"]
    for study in VETO_STUDIES:
        validate(study, prior["sources"][study.name])
        paths.append(study / ("pairs.jsonl.gz" if study in (GEN, ORIGINAL) else "audit/pairs.jsonl.gz"))
    return excluded(paths)


def apply_vetoes(status, veto):
    changes = []
    for k, n in sorted(veto.intersection(status)):
        if status[k, n] in PASS:
            changes.append(dict(input_key=k, normalized_candidate=n, previous=status[k, n]))
            status[k, n] = "counterexample"
    return changes


def check_parent(prior, original_pairs, claims, status, metrics):
    """Additional child evidence can veto a parent key. It cannot restore or rename a parent claim."""
    for seed in FRESH:
        label = f"{seed}/{PARENT_ARM}"
        old, new = prior["runs"][label], metrics[label]
        require(
            all(
                old[k] == new[k]
                for k in (
                    "typed",
                    "typed_repeats",
                    "sat_calls",
                    "wall_s",
                    "cuda_stream_s",
                )
            ),
            "Parent typing or cost changed",
        )
        expected = {
            (r["input_key"], r["normalized_candidate"]): r for r in original_pairs if label in r["arms"]
        }
        observed = {p: arms[label] for p, arms in claims.items() if label in arms}
        require(
            observed.keys() == expected.keys()
            and all(canonical(t) == canonical(expected[p]["arms"][label]) for p, t in observed.items()),
            "Parent claims changed",
        )
        eligible = {p for p, r in expected.items() if r["pooled_stress"] in PASS}
        retained = {p for p in observed if status[p] in PASS}
        require(
            len(eligible) == old["pairs"] and retained <= eligible and len(retained) == new["pairs"],
            "Previously excluded parent pair recovered",
        )


def record(folder, name, obj, native):
    """Compare the canonical JSON encoding, including tuple-valued curve points."""
    path = folder / f"{name}.jsonl.gz"
    if native:
        publish_rows(path, obj)
    require(canonical(list(rows(path))) == canonical(obj), f"Changed {name}")


def compare(folder, native):
    design, registered = preflight()
    prior = read(PARENT / "audit/summary.json")
    require(prior["adapters"][PARENT_ARM] == registered[PARENT_ARM], "Parent policy changed")
    veto = previous_vetoes(prior)
    plan = runs()
    inputs, refs, support, data, claims, surfaces, incidents, adapters = ledger(plan)
    require(
        len(inputs) == 409
        and sum(r["origin"] == "alloy4fun" for r in inputs.values()) == 217
        and set(data) == set(plan)
        and len(plan) == 6
        and adapters == registered,
        "Incomplete parent-child comparison",
    )
    print(f"Verified the six paired search ledgers. Replaying {len(surfaces)} spellings.", flush=True)
    status, quality, border = proofs(folder, inputs, refs, claims, surfaces, incidents, native)
    changes = apply_vetoes(status, veto)
    metrics, curves = count_runs(inputs, data, claims, status, quality)
    check_parent(prior, list(rows(PARENT / "audit/pairs.jsonl.gz")), claims, status, metrics)
    estimates = estimate(metrics, groups_for(inputs), ARMS, FRESH, [CONTRAST])
    summary = dict(
        runs={label: {k: v for k, v in m.items() if k != "by_input"} for label, m in metrics.items()},
        estimates=estimates,
        adapters=adapters,
        verdicts=dict(Counter(status.values())),
        additional_vetoes=changes,
        borderline=border,
        incidents=len(incidents),
        sources={**prior["sources"], PARENT.name: PARENT_SEAL},
        parent=design["parent"],
        training_stamp=design["training"],
        design_sha256=file_hash(CHILD / "design.json"),
        parent_design_sha256=file_hash(PARENT / "design.json"),
        audit_scripts={
            p.name: file_hash(p)
            for p in [
                Path(__file__),
                *(
                    Path(__file__).with_name(name)
                    for name in (
                        "v37_next_compare.py",
                        "v37_control_novelty.py",
                        "v37_next_search.py",
                        "v37_search_audit.py",
                        "v37_law_quality.py",
                        "v37_child_train.py",
                    )
                ),
            ]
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    out = CHILD / "audit"
    if args.native:
        require(not out.exists() and not (CHILD / "SHA256SUMS").exists(), "Already audited")
        with TemporaryDirectory(dir=CHILD) as tmp:
            folder = Path(tmp) / "audit"
            folder.mkdir()
            compare(folder, True)
            seal(folder)
            folder.rename(out)
    else:
        validate(out)
        compare(out, False)
    print("Verified all six matched runs", flush=True)


if __name__ == "__main__":
    main()
