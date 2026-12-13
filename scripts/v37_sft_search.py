#!/usr/bin/env python3
"""Evaluate exact pre-RLVR Hard B weights or an explicitly selected matched SFT replica."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re

from audit_pivot32 import read, require, write
from replicate import ROOT, digest
from v37_next_native import validate
import v37_next_search as search

ARM = "sft-only"
STUDY = search.BASELINE.parent / ARM
WORK = ROOT / "build/v3.7-next" / ARM
FOLLOWUP = search.BASELINE.parent / "followup-controls/design.json"
HARD = search.BASELINE.parent / "hard-residual"
HARD_SHA256 = "13e247d7f2d862cdf4c39c6bcad20f54afc8acdfd9a1dc890982ec747c4a1e8b"
SEEDS = (7497, 7498, 7499)
CONTROLS = ("untuned", "rloo-all", "hard-a", "hard-b")
REPLICA_CAVEAT = (
    "The matched SFT-only replica follows the same supervised training schedule, but its final tensors "
    "differ from Hard B's recorded pre-RLVR state. The comparison includes numerical replay drift "
    "and cannot isolate the effect of the 706 RLVR updates."
)
SHARED = (
    "allocation",
    "allocation_seed",
    "audit",
    "baseline_sha256",
    "draws_per_seed_arm",
    "evaluation_baseline",
    "human_residual_predicates",
    "larger_bounds",
    "ledger",
    "mutation_slots_per_seed_arm",
    "pipeline",
    "primary",
    "release",
    "residual_predicates",
    "search",
    "search_policy",
    "secondary",
    "timeout_recovery",
)


def adapter_config(path):
    """Only the local base path and serialization order of the target set are incidental."""
    config = read(path)
    config.pop("base_model_name_or_path", None)
    config["target_modules"] = sorted(config["target_modules"])
    return config


def checkpoint(study, source, *, matched_replica=False):
    """Bind both the serialized adapter and its tensor values to the prefit boundary."""
    directory = study / "training" / ARM
    validate(directory)
    model = directory / "adapter"
    spec = dict(adapter=str(model.relative_to(ROOT)), training_baseline="v3.7")
    entry = search.policy_entry(spec)
    report = read(directory / "report.json")
    parent = read(source / "report.json")
    require(
        report["arm"] == ARM
        and report["stage"] == "sft"
        and report["algorithm"] == "SFT"
        and report["updates"] == parent["rest_updates"] == 2732
        and report["rest_examples"] == parent["rest_examples"] == 10926
        and report["groups"] == report.get("draws", 0) == 0
        and entry["correctness_policy"] is None
        and report["settings"]["rest"] == parent["settings"]["rest"]
        and report["info"]["initial_adapter"] == parent["info"]["initial_adapter"],
        "Expected only the 2,732 expert-prefit updates and no RLVR groups",
    )
    require(
        adapter_config(model / "adapter_config.json")
        == adapter_config(source / "adapter/adapter_config.json"),
        "LoRA configuration changed at the prefit boundary",
    )
    tensors = report["rest_adapter_sha256"]
    original = parent["rest_adapter_sha256"]
    require(
        isinstance(matched_replica, bool) and report.get("replica", False) is matched_replica,
        "Training receipt and explicit --matched-replica selection disagree",
    )
    if matched_replica:
        require(
            report.get("original_rest_adapter_sha256") == original
            and isinstance(tensors, str)
            and re.fullmatch(r"[0-9a-f]{64}", tensors)
            and tensors != original,
            "Matched replica must identify both Hard B's original digest and its distinct replay digest",
        )
    else:
        require(tensors == original, "SFT-only weights differ from Hard B before the first RLVR update")
    return spec, dict(
        policy=entry,
        replica=matched_replica,
        original_rest_adapter_sha256=original,
        rest_adapter_sha256=tensors,
        rest_examples=report["rest_examples"],
        hard_b_report_sha256=digest(source / "report.json"),
        training_manifest_sha256=digest(directory / "SHA256SUMS"),
    )


def design_for(study, timestamp, *, matched_replica=False):
    validate(HARD, HARD_SHA256)
    parent = search.registration(HARD)
    followup = read(FOLLOWUP)
    require(
        followup["previously_evaluated_seeds"] == list(SEEDS)
        and followup["inputs"] == parent["residual_predicates"]
        and followup["human"] == parent["human_residual_predicates"]
        and followup["neural_draws"] == parent["draws_per_seed_arm"]
        and followup["mutation_slots"] == parent["mutation_slots_per_seed_arm"]
        and followup["contrasts"]
        == [f"hard-b minus {ARM}", *(f"{ARM} minus {a}" for a in CONTROLS if a != "hard-b")],
        "Incompatible follow-up registration",
    )
    spec, training = checkpoint(study, HARD / "training/hard-b", matched_replica=matched_replica)
    design = dict(
        **{k: parent[k] for k in SHARED},
        registered_utc=timestamp,
        registration_code_sha256=digest(Path(__file__)),
        followup_design_sha256=digest(FOLLOWUP),
        question="What changed when Hard B continued from its exact expert-prefit weights through 706 RLVR updates?",
        initialization="Recover the Hard B adapter immediately after 10,926 expert demonstrations. "
        "Require identical tensor names, shapes, dtypes and values before generation.",
        checkpoint_mode="matched-replica" if matched_replica else "exact",
        training=training,
        arms={ARM: spec},
        seeds=list(SEEDS),
        pair_order=[[ARM] for _ in SEEDS],
        controls=dict(study=str(HARD.relative_to(ROOT)), arms=list(CONTROLS), study_sha256=HARD_SHA256),
        contrasts=followup["contrasts"],
        analysis=followup["inference"],
        novelty=followup["novelty"],
    )
    if matched_replica:
        design.update(
            question="How does a matched SFT-only replica compare with Hard B and the other fixed policies?",
            initialization="Repeat Hard B's 2,732 supervised updates on the original 10,926 expert demonstrations. "
            "Pin the resulting replica weights before generation.",
            protocol_deviation=REPLICA_CAVEAT,
            analysis=followup["inference"] + " " + REPLICA_CAVEAT,
        )
    return design


def registration(study=STUDY, *, matched_replica=False):
    design = search.registration(study)
    require(
        design["training"]["replica"] is matched_replica,
        "Registered checkpoint and explicit --matched-replica selection disagree",
    )
    require(
        design == design_for(study, design["registered_utc"], matched_replica=matched_replica),
        "Changed SFT-only registration",
    )
    return design


def registry(study, design, publish=False):
    require(read(study / "design.json") == design and set(design["arms"]) == {ARM}, "Wrong SFT study")
    require(
        search.policy_entry(design["arms"][ARM]) == design["training"]["policy"],
        "Registered SFT adapter or report changed",
    )
    return search.registry(study, design, publish=publish)


def check_protocol(study, folder, seed, arm, entry, registry_sha):
    require(
        arm == ARM and seed in SEEDS and entry == read(study / "design.json")["training"]["policy"],
        "Unregistered SFT seed or checkpoint",
    )
    search.check_protocol(study, folder, seed, arm, entry, registry_sha)
    require(
        digest(folder / "allocation.json") == digest(HARD / f"seed-{seed}/hard-b/allocation.json"),
        "Unmatched SFT allocation",
    )


def verify_checkpoint(study, *, matched_replica):
    # Never treat failure to restore exact tensors as consent to change the comparison.
    if matched_replica:
        from v37_sft_replica import verify
    else:
        from v37_sft_restore import verify
    verify(study / "training" / ARM)


def prepare(study=STUDY, *, matched_replica=False):
    verify_checkpoint(study, matched_replica=matched_replica)
    path = study / "design.json"
    if not path.exists():
        require(
            not (study / "policies.json").exists() and not any(study.glob("seed-*")),
            "Cannot register after search",
        )
        write(
            path, design_for(study, datetime.now(timezone.utc).isoformat(), matched_replica=matched_replica)
        )
    design = registration(study, matched_replica=matched_replica)
    search.inputs(design)
    return registry(study, design, publish=True)


def audit(study, base, data, entries, registry_sha):
    """Read-only replay of every prompt, RNG seed, mask and cost against the published arms."""
    screen, index, _ = data
    tokenizer, stops = search.replay_tokenizer(base)
    for seed in SEEDS:
        folder = study / f"seed-{seed}" / ARM
        validate(folder)
        check_protocol(study, folder, seed, ARM, entries[ARM], registry_sha)
        replayed = search.replay_prompts(
            screen,
            folder,
            tokenizer,
            stops,
            index=index,
            registration=digest(study / "design.json"),
        )
        require(replayed == read(folder / "prompt-audit.json"), f"Different SFT prompt replay for {seed}")
        print(f"Verified {seed}/{ARM} with {replayed['neural_draws']} neural draws", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("prepare", "check", "series", "audit"))
    parser.add_argument(
        "--matched-replica",
        action="store_true",
        help="Select a supervised replay with different final weights. Required at every stage.",
    )
    parser.add_argument("--base", type=Path)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--work", type=Path, default=WORK)
    args = parser.parse_args()
    args.study, args.work = args.study.resolve(), args.work.resolve()
    require(
        args.study == STUDY and not args.work.is_relative_to(ROOT / "evidence"),
        "Keep scratch separate from the registered SFT-only archive",
    )
    if args.matched_replica:
        print(REPLICA_CAVEAT, flush=True)
    if args.stage == "prepare":
        _, registry_sha = prepare(args.study, matched_replica=args.matched_replica)
        print(f"Registered SFT-only policy {registry_sha}", flush=True)
        return
    design = registration(args.study, matched_replica=args.matched_replica)
    entries, registry_sha = registry(args.study, design)
    data = search.inputs(design)
    if args.stage == "check":
        print("Verified SFT-only weights, 409 inputs and three matched 5,192-draw budgets")
        return
    if args.base is None:
        parser.error("--base is required for generation or tokenizer replay")
    args.base = args.base.resolve()
    if args.stage == "series":
        require(not (args.study / "SHA256SUMS").exists(), "Study already sealed")
        if args.matched_replica:
            verify_checkpoint(args.study, matched_replica=True)
        search.series(args, design, data[0], entries, registry_sha)
    audit(args.study, args.base, data, entries, registry_sha)


if __name__ == "__main__":
    main()
