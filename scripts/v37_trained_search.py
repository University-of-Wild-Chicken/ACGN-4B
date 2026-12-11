#!/usr/bin/env python3
"""Evaluate both v3.7-trained policies on the frozen v3.7 CPU residual."""
import time

INVOKED = time.monotonic()

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

from frontier_feedback_audit import replay_tokenizer
from frontier_model import load_policy
from full_menu_series import ARMS, run, seal
from replicate import ROOT, digest, read
from residual_feedback_audit import check as replay_prompts
from residual_search import NativeSearch, run_residual
from rl.equality_explorer.exclusion_mutation import write_json
from v37_bank import CLASSES, COMMIT, NORMALIZER, RELEASE
from v37_cpu import frontier_type, load_handoff
from v37_model import validated_index
from v37_recovery_audit import POLICY
import v37_timeout

DESIGN = "314bdbf2a04247068ad478f4568767eac97ebf18d6ecaf3f82831773f7179f6c"
STUDY = ROOT / "evidence/v3.7/trained-multiseed"
WORK = ROOT / "build/v3.7-trained/search"
DRIVER = Path(__file__).resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def registration(study):
    require(digest(study / "design.json") == DESIGN, "Unregistered experiment design")
    design = read(study / "design.json")
    baseline = ROOT / design["evaluation_baseline"]
    for filename, expected in design["baseline_sha256"].items():
        require(
            digest(baseline / filename) == expected,
            f"Changed frozen baseline: {filename}",
        )
    require(design["release"]["commit"] == COMMIT, "Unexpected verifier release")
    require(
        digest(Path(v37_timeout.__file__)) == POLICY,
        "Changed negative-only timeout recovery",
    )
    return design, baseline


def policy_entry(study, arm, design, training_registration):
    stage = study / "training" / arm
    manifest = stage / "SHA256SUMS"
    files = {}
    for line in manifest.read_text().splitlines():
        checksum, filename = line.split("  ", 1)
        require(filename not in files, "Repeated training manifest entry")
        require(
            digest(stage / filename) == checksum,
            f"Training archive differs: {filename}",
        )
        files[filename] = checksum
    required_files = {
        "report.json",
        "training.jsonl.gz",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    }
    require(required_files <= files.keys(), "Incomplete training archive")
    report = read(stage / "report.json")
    training = design["training"]
    settings = report["settings"]
    require(
        report["complete"]
        and report["stage"] == "rl"
        and report["algorithm"] == "RLOO"
        and report["updates"] == report["groups"] == 706
        and report["draws"] == 5648
        and report["ordered_inputs_sha256"] == training["ordered_input_keys_sha256"]
        and report["base_receipt_sha256"] == training["base_receipt_sha256"]
        and settings["acgn_commit"] == COMMIT
        and settings["verifier_pipeline"] == design["pipeline"]
        and settings["verifier_build_sha256"] == digest(CLASSES.parent / "build.json")
        and settings["correctness_policy"] == design["arms"][arm]
        and all(settings[k] == v for k, v in training["settings"].items())
        and not report.get("parent_adapter_sha256")
        and files["adapter/adapter_model.safetensors"] == report["adapter_sha256"]
        and report["info"]["initial_adapter"]["all_B_zero"] is True
        and settings["driver_sha256"]
        == training_registration["direct_training_code_sha256"]["scripts/v37_train.py"]
        and report["trainer_sha256"]
        == training_registration["direct_training_code_sha256"][
            "scripts/symmetric_rlvr.py"
        ]
        and files["adapter/adapter_config.json"] == report["adapter_config_sha256"],
        f"Invalid v3.7 training receipt for {arm}",
    )
    return dict(
        adapter_sha256=report["adapter_sha256"],
        adapter_config_sha256=report["adapter_config_sha256"],
        training_report_sha256=files["report.json"],
        initial_lora_sha256=report["info"]["initial_adapter"]["sha256"],
        training_ledger_sha256=report["ledger_sha256"],
        training_manifest_sha256=digest(manifest),
        ordered_inputs_sha256=report["ordered_inputs_sha256"],
        correctness_policy=settings["correctness_policy"],
    )


def registry(study, design, *, publish=False):
    training_registration = study / "training/registration.json"
    registration_data = read(training_registration)
    require(
        registration_data["design_sha256"] == DESIGN
        and registration_data["acgn_commit"] == COMMIT,
        "Training registration differs",
    )
    entries = {
        arm: policy_entry(study, arm, design, registration_data)
        for arm in design["arms"]
    }
    require(
        len({v["initial_lora_sha256"] for v in entries.values()}) == 1,
        "Initial LoRA states differ",
    )
    data = dict(
        design_sha256=DESIGN,
        acgn_commit=COMMIT,
        training_baseline="v3.7",
        training_registration_sha256=digest(training_registration),
        policies=entries,
    )
    path = study / "policies.json"
    if publish and not path.exists():
        # Publish the complete two-checkpoint identity before invoking any held-out model.
        temporary = path.with_suffix(".partial")
        with temporary.open("x") as output:
            json.dump(data, output, sort_keys=True, indent=2)
            output.write("\n")
        temporary.replace(path)
    require(
        read(path) == data,
        "Registered model identities differ from the training artifacts",
    )
    return entries, digest(path)


def shared_inputs(design, baseline):
    screen = load_handoff(baseline)
    counts = Counter(screen.budgets.values())
    require(counts == {12: 125, 13: 284}, "Frozen per-input allocation differs")
    require(
        len(screen.residual) == design["residual_predicates"]
        and sum(screen.budgets.values()) == design["draws_per_seed_arm"],
        "Residual cohort or budget differs",
    )
    return screen


def validate_search_protocol(folder, seed, arm, entry, registry_sha, bank, baseline):
    proto = read(folder / "protocol.json")
    meta = proto["model_metadata"]
    require(
        proto["arm"] == arm
        and proto["seed"] == seed
        and proto["acgn"] == COMMIT
        and proto["registered_protocol_sha256"] == DESIGN
        and proto["multiseed_runner_sha256"] == digest(DRIVER)
        and proto["allocation_seed"] == 7493
        and proto["batch_size"] == 8
        and meta["training_baseline"] == "v3.7"
        and meta["policy_registry_sha256"] == registry_sha
        and meta["adapter_sha256"] == entry["adapter_sha256"]
        and meta["adapter_config_sha256"] == entry["adapter_config_sha256"]
        and meta["training_report_sha256"]
        == meta["adapter_report_sha256"]
        == entry["training_report_sha256"]
        and meta["correctness_policy"] == entry["correctness_policy"]
        and meta["strict_timeout_recovery_sha256"] == POLICY
        and meta["exclusion"] == "all-sampled"
        and meta["bank_sha256"] == bank["build_report"]["index_sha256"]
        and meta["bank_report_sha256"]
        == digest(baseline / "retrieval/training-bank.json")
        and meta["bank_native_sha256"] == bank["native_sha256"],
        f"Search protocol differs for {seed}/{arm}",
    )
    prior = read(baseline / f"seed-{seed}" / arm / "protocol.json")
    shared = (
        "allocation_sha256",
        "cpu_draws_sha256",
        "cpu_protocol_sha256",
        "schedule_sha256",
        "menu_sha256",
        "references_sha256",
        "verifier_sha256",
        "normalizer_sha256",
        "source_sha256",
    )
    decoding = (
        "base_revision",
        "decoder_sha256",
        "eos_ids",
        "policy_sha256",
        "temperature",
        "context",
        "horizon",
        "pivot_reserve",
        "prompt_builder_sha256",
        "retrieval_sha256",
        "model_loader_sha256",
        "packages",
        "cuda_runtime",
    )
    require(
        all(proto[k] == prior[k] for k in shared), "Frozen search or allocation differs"
    )
    require(
        all(meta[k] == prior["model_metadata"][k] for k in decoding),
        "Decoder differs from v3.7 baseline",
    )


def run_one(args, design, baseline, screen, entry, registry_sha):
    started = time.monotonic()
    index, bank = validated_index(baseline)
    folder = args.work / f"seed-{args.seed}" / args.arm
    if args.stage == "run":
        require(not folder.exists(), f"Choose a fresh search directory: {folder}")
        params = SimpleNamespace(
            condition="frontier",
            exclusion="all-sampled",
            adapter=args.study / "training" / args.arm / "adapter",
            base=args.base,
            search_seed=args.seed,
            limit=None,
            output=folder,
            batch_size=8,
        )
        policy, meta = load_policy(
            params, index, bank["build_report"]["index_sha256"], started, INVOKED
        )
        meta.update(
            training_baseline="v3.7",
            policy_registry_sha256=registry_sha,
            adapter_config_sha256=entry["adapter_config_sha256"],
            training_report_sha256=entry["training_report_sha256"],
            bank_report_sha256=digest(baseline / "retrieval/training-bank.json"),
            bank_native_sha256=bank["native_sha256"],
            strict_timeout_recovery="double typed timeout; reject only on a scope-3 SAT counterexample",
            strict_timeout_recovery_sha256=POLICY,
        )
        engine = v37_timeout.guard_frontier(frontier_type(args.seed))
        runtime = NativeSearch(RELEASE, CLASSES, NORMALIZER, engine, DESIGN, DRIVER)
        run_residual(params, policy, screen, meta, INVOKED, runtime=runtime)
    validate_search_protocol(
        folder, args.seed, args.arm, entry, registry_sha, bank, baseline
    )
    if args.stage == "audit":
        tokenizer, stops = replay_tokenizer(args.base)
        result = replay_prompts(
            screen, folder, tokenizer, stops, index=index, registration=DESIGN
        )
        target = args.audit_output or folder / "prompt-audit.json"
        if target.exists():
            require(read(target) == result, "Prompt or exclusion-mask replay disagrees")
        else:
            write_json(target, result)
        print(result, flush=True)


def series(args, design, baseline, screen, entries, registry_sha):
    require(args.work != args.study, "Use separate archive and temporary directories")
    _, bank = validated_index(baseline)
    counts = Counter(screen.budgets.values())
    for seed, order in zip(design["seeds"], design["pair_order"], strict=True):
        for arm in order:
            folder = args.work / f"seed-{seed}" / arm
            target = args.study / f"seed-{seed}" / arm
            folder.parent.mkdir(parents=True, exist_ok=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            opts = [
                "--base",
                args.base,
                "--work",
                args.work,
                "--study",
                args.study,
                "--seed",
                seed,
                "--arm",
                arm,
            ]
            if not (folder / "summary.json").exists():
                run(DRIVER.name, ["run", *opts], folder.with_suffix(".log"))
            if not (folder / "prompt-audit.json").exists():
                run(DRIVER.name, ["audit", *opts], folder.with_suffix(".audit.log"))
            entry = entries[arm]
            validate_search_protocol(
                folder, seed, arm, entry, registry_sha, bank, baseline
            )
            seal(
                folder,
                target,
                *ARMS[arm],
                expected_counts=counts,
                adapter_sha256=entry["adapter_sha256"],
                correctness_policy=entry["correctness_policy"],
            )
            print(
                f"Sealed {seed}/{arm}: {read(folder / 'summary.json')['discoveries']} online discoveries",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "prepare", "series", "run", "audit"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=("rloo-all", "escape-all"))
    args = parser.parse_args()
    args.study, args.work = args.study.resolve(), args.work.resolve()
    design, baseline = registration(args.study)
    screen = shared_inputs(design, baseline)
    if args.stage == "check":
        _, bank = validated_index(baseline)
        print(
            f"{len(screen.residual)} residual inputs, {bank['build_report']['entries']} training examples, {sum(screen.budgets.values())} neural draws per arm/seed"
        )
        return
    entries, registry_sha = registry(
        args.study, design, publish=args.stage in ("prepare", "series")
    )
    if args.stage == "prepare":
        print(f"Validated both v3.7-trained policies: {registry_sha}")
        return
    if args.base is None:
        parser.error("--base is required for GPU search and prompt replay")
    args.base = args.base.resolve()
    if args.stage == "series":
        series(args, design, baseline, screen, entries, registry_sha)
    else:
        if args.seed not in design["seeds"] or args.arm not in entries:
            parser.error("Single-arm runs require a registered --seed and --arm")
        run_one(args, design, baseline, screen, entries[args.arm], registry_sha)


if __name__ == "__main__":
    main()
