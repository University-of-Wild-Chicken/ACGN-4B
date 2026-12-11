#!/usr/bin/env python3
"""Replay the newly v3.7-trained policies on the frozen CPU residual and pool native counterexamples."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_pivot32 import file_hash, read, require, rows, write
from multiseed_ledger import NAMES, SEEDS, manifest
from v37_audit_native import COMMIT, PIPELINE, ROOT, schedule, term_worker
from v37_recovery_audit import POLICY
from v37_search_audit import audit
from v37_training_audit import (
    DESIGN,
    STUDY,
    TRAINING_DESIGN,
    TRAIN_FILES,
    TRANSFER,
    freeze,
    qualify_pair,
)


# These values describe the forward pass and search, not how the adapter was trained.
MATCHED = (
    "base_revision",
    "base_receipt_sha256",
    "adapter_updates",
    "adapter_algorithm",
    "adapter_training_groups",
    "retrieval",
    "bank_sha256",
    "bank_report_sha256",
    "bank_native_sha256",
    "decoder_sha256",
    "retrieval_sha256",
    "prompt_builder_sha256",
    "model_loader_sha256",
    "condition",
    "exclusion",
    "temperature",
    "context",
    "horizon",
    "pivot_reserve",
    "eos_ids",
    "policy_sha256",
    "packages",
    "cuda_runtime",
    "gpu",
)


def policies(study):
    design, _ = freeze(study)
    trained = qualify_pair(study)
    registry = read(study / "policies.json")
    require(
        registry["design_sha256"] == DESIGN
        and registry["training_registration_sha256"] == TRAINING_DESIGN
        and registry["acgn_commit"] == COMMIT
        and registry["training_baseline"] == "v3.7"
        and set(registry["policies"]) == set(NAMES),
        "Incompatible policy registry",
    )
    for name in NAMES:
        entry = registry["policies"][name]
        folder = study / "training" / name
        files = manifest(folder, TRAIN_FILES)
        require(
            entry["adapter_sha256"]
            == trained[name]["adapter_sha256"]
            == files["adapter/adapter_model.safetensors"]
            and entry["adapter_config_sha256"] == files["adapter/adapter_config.json"]
            and entry["training_report_sha256"]
            == trained[name]["report_sha256"]
            == files["report.json"]
            and entry["training_manifest_sha256"] == file_hash(folder / "SHA256SUMS")
            and entry["ordered_inputs_sha256"] == trained[name]["ordered_inputs_sha256"]
            and entry["correctness_policy"] == design["arms"][name],
            "The registry does not describe the trained adapter",
        )
    return registry["policies"]


def check_policy(root, name, seed, protocol, receipts):
    meta = protocol["model_metadata"]
    prior = read(TRANSFER / f"seed-{seed}" / name / "protocol.json")
    old = prior["model_metadata"]
    entry = read(root / "policies.json")["policies"][name]
    bank = read(TRANSFER / "retrieval/training-bank.json")
    require(
        protocol["registered_protocol_sha256"] == DESIGN
        and protocol["multiseed_runner_sha256"]
        == file_hash(ROOT / "scripts/v37_trained_search.py")
        and protocol["source_sha256"] == prior["source_sha256"]
        and protocol["allocation_sha256"] == prior["allocation_sha256"]
        and all(meta[k] == old[k] for k in MATCHED)
        and meta["training_baseline"] == "v3.7"
        and meta["exclusion"] == "all-sampled"
        and meta["policy_registry_sha256"] == file_hash(root / "policies.json")
        and meta["adapter_sha256"] == entry["adapter_sha256"]
        and meta["adapter_config_sha256"] == entry["adapter_config_sha256"]
        and meta["adapter_report_sha256"]
        == meta["training_report_sha256"]
        == entry["training_report_sha256"]
        and meta["correctness_policy"] == entry["correctness_policy"]
        and meta["strict_timeout_recovery_sha256"]
        == file_hash(ROOT / "scripts/v37_timeout.py")
        == POLICY
        and meta["bank_native_sha256"]
        == file_hash(TRANSFER / "retrieval/native.jsonl.gz")
        and meta["bank_report_sha256"]
        == file_hash(TRANSFER / "retrieval/training-bank.json")
        and bank["heldout_input_or_group_overlap"] == 0
        and bank["acgn"] == COMMIT
        and all(
            bank[k] == receipts[k] for k in ("verifier_sha256", "normalizer_sha256")
        ),
        f"Training, verifier, retrieval, search, or decoding provenance changed for {seed}/{name}",
    )


def timeout_audit(study, native):
    target = study / "timeout-audit.json"
    inputs = schedule()
    if native:
        previous = {}
    else:
        previous = read(target)["native_witnesses"]
    witnesses = {}
    arms = {}
    with TemporaryDirectory() as tmp, (
        term_worker(Path(tmp)) if native else nullcontext()
    ) as request:
        for seed in SEEDS:
            for name in NAMES:
                recoveries = []
                for event in rows(study / f"seed-{seed}" / name / "draws.jsonl.gz"):
                    v = event.get("verification") or {}
                    if not v.get("recovery"):
                        continue
                    k, candidate = event["input_key"], event["candidate"]
                    times = v["strict_timeout_attempts"]
                    require(
                        v["status"] == "COUNTEREXAMPLE"
                        and v["typed"]
                        and not v["accepted"]
                        and v["counterexample"]
                        and v["counterexample_instance"]
                        and v["correctness_reward"] == 0
                        and v["canonical_status"] == "TIMEOUT"
                        and v["canonical_equal"] is None
                        and "command_rules" not in v
                        and v["recovery"] == "strict-double-timeout-concrete-mismatch"
                        and v["recovery_policy_sha256"] == POLICY
                        and v["solver"] == "sat4j"
                        and v["scope"] == v["bitwidth"] == v["maxseq"] == 3
                        and len(times) == 2
                        and all(
                            t["status"] == "TIMEOUT"
                            and t["typed"]
                            and t["seconds"] >= 59.5
                            for t in times
                        )
                        and not any(
                            event[f]
                            for f in ("discovery", "possible_discovery", "promoted")
                        ),
                        "Unsafe timeout adjudication",
                    )
                    ident = f"{k}/{event['candidate_sha256']}"
                    if ident not in witnesses:
                        if native:
                            wit = request(
                                id=ident,
                                source=inputs[k]["source"],
                                candidate=candidate,
                                context=inputs[k]["context"],
                                scope=3,
                                bitwidth=3,
                            )
                            witnesses[ident] = dict(
                                input_key=k, candidate=candidate, result=wit
                            )
                        else:
                            witnesses[ident] = previous[ident]
                    row = witnesses[ident]
                    wit = row["result"]
                    require(
                        row["input_key"] == k
                        and row["candidate"] == candidate
                        and wit["scope"] == wit["bitwidth"] == 3
                        and wit["solver"] == "sat4j"
                        and wit["mismatch"]
                        and wit["source"] != wit["candidate"]
                        and wit["assignments"],
                        "The independent native worker did not reproduce the negative recovery",
                    )
                    recoveries.append(
                        dict(
                            witness=ident,
                            ordinal=event["ordinal"],
                            residual_slot=event["residual_slot"],
                            stage=event["stage"],
                            strict_timeout_attempts=times,
                        )
                    )
                arms[f"{seed}/{name}"] = recoveries
    result = dict(
        acgn=COMMIT,
        pipeline=PIPELINE,
        policy_sha256=POLICY,
        arms=arms,
        native_witnesses=witnesses,
    )
    if native:
        write(target, result)
    else:
        require(read(target) == result, "Timeout recovery evidence changed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    policies(args.study)
    timeout_audit(args.study, args.native)
    audit(
        args.study,
        args.study / "audit",
        args.native,
        shared=TRANSFER,
        check_policy=check_policy,
    )
