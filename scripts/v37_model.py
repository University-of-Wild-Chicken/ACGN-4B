#!/usr/bin/env python3
"""Run the frozen v3.6 all-sampled policies on the v3.7 CPU residual."""
import time

STARTED = time.monotonic()

import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from frontier_feedback_audit import replay_tokenizer, sealed_schedule
from frontier_model import load_index, load_policy
from full_menu_series import ARMS, run, seal
from replicate import ROOT, SEED, digest, read
from residual_feedback_audit import check
from residual_search import NativeSearch, run_residual
from rl.equality_explorer.exclusion_mutation import write_json
from v37_bank import CLASSES, COMMIT, NORMALIZER, RELEASE, STUDY
from v37_cpu import frontier_type, load_handoff

DESIGN = "fc852bf24b3dd3c907e08007805ca8b7b0228b4cf75348fc440e5d3091d7b357"


def registration(study):
    design = read(study / "design.json")
    if digest(study / "design.json") != DESIGN:
        raise ValueError("The experimental conditions differ from the registered design")
    if design["release"]["commit"] != COMMIT or design["allocation_seed"] != SEED:
        raise ValueError("Wrong release or allocation seed")
    return design


def validated_index(study):
    folder = study / "retrieval"
    report = read(folder / "training-bank.json")
    original = read(ROOT / "evidence/v3.6/training-bank.json")
    if not (
        report["acgn"] == COMMIT
        and report["heldout_input_or_group_overlap"] == 0
        and report["candidate_pool_sha256"] == original["build_report"]["index_sha256"]
        and report["native_sha256"] == digest(folder / "native.jsonl.gz")
        and report["verifier_sha256"] == digest(CLASSES.parent / "build.json")
        and report["normalizer_sha256"] == digest(NORMALIZER / "build.json")
        and report["bank_gzip_sha256"] == digest(folder / "initial-bank.jsonl.gz")
    ):
        raise ValueError("Wrong training bank qualifications")
    index = load_index(sealed_schedule(), folder / "initial-bank.jsonl.gz", folder / "training-bank.json")
    return index, report


def run_one(args, design):
    started = time.monotonic()
    screen = load_handoff(args.study)
    if args.seed not in design["seeds"] or args.arm not in design["adapter_sha256"]:
        raise ValueError("Unregistered seed or checkpoint")
    model, mask = ARMS[args.arm]
    index, bank = validated_index(args.study)
    adapter = ROOT / "replication/adapters" / model / "adapter"
    if digest(adapter / "adapter_model.safetensors") != design["adapter_sha256"][args.arm]:
        raise ValueError("Checkpoint differs from the registered policy")
    folder = args.work / f"seed-{args.seed}" / args.arm
    bank_hash = bank["build_report"]["index_sha256"]
    if args.stage == "run":
        if folder.exists():
            raise ValueError(f"Choose a fresh arm directory: {folder}")
        params = SimpleNamespace(
            condition="frontier", exclusion=mask, adapter=adapter, base=args.base,
            search_seed=args.seed, limit=None, output=folder, batch_size=8,
        )
        policy, metadata = load_policy(params, index, bank_hash, started, STARTED)
        metadata.update(
            bank_report_sha256=digest(args.study / "retrieval/training-bank.json"),
            bank_native_sha256=bank["native_sha256"], training_baseline="v3.6",
        )
        engine = frontier_type(args.seed)
        if args.counterexample_recovery:
            import v37_timeout
            engine = v37_timeout.guard_frontier(engine)
            metadata.update(strict_timeout_recovery="double typed timeout; reject only on a scope-3 SAT counterexample",
                            strict_timeout_recovery_sha256=digest(Path(v37_timeout.__file__)))
        runtime = NativeSearch(RELEASE, CLASSES, NORMALIZER, engine, DESIGN, Path(__file__))
        run_residual(params, policy, screen, metadata, STARTED, runtime=runtime)
        return

    proto = read(folder / "protocol.json")
    if not (
        proto["seed"] == args.seed and proto["acgn"] == COMMIT and proto["allocation_seed"] == SEED
        and proto["registered_protocol_sha256"] == DESIGN and proto["model_metadata"]["bank_sha256"] == bank_hash
    ):
        raise ValueError("Wrong search evidence")
    tokenizer, stops = replay_tokenizer(args.base)
    result = check(screen, folder, tokenizer, stops, index=index, registration=DESIGN)
    target = args.audit_output or (folder / "prompt-audit.json")
    if target.exists():
        if read(target) != result:
            raise ValueError(f"Replayed prompts differ from {target}")
    else:
        write_json(target, result)
    print(result, flush=True)


def series(args, design):
    screen = load_handoff(args.study)
    counts = Counter(screen.budgets.values())
    if sum(screen.budgets.values()) != design["draws_per_seed_arm"] or len(screen.budgets) != len(screen.residual):
        raise ValueError("Incorrect per-arm budget")
    for seed, arms in zip(design["seeds"], design["pair_order"], strict=True):
        seed_output = args.study / f"seed-{seed}"
        seed_work = args.work / f"seed-{seed}"
        seed_output.mkdir(parents=True, exist_ok=True)
        seed_work.mkdir(parents=True, exist_ok=True)
        for arm in arms:
            folder = seed_work / arm
            model, mask = ARMS[arm]
            options = ["--work", args.work, "--study", args.study, "--base", args.base, "--seed", seed, "--arm", arm]
            if args.counterexample_recovery:
                options.append("--counterexample-recovery")
            if not (folder / "summary.json").exists():
                run("v37_model.py", ["run", *options], seed_work / f"{arm}.log")
            if not (folder / "prompt-audit.json").exists():
                run("v37_model.py", ["audit", *options], seed_work / f"{arm}.audit.log")
            proto = read(folder / "protocol.json")
            if not (
                proto["registered_protocol_sha256"] == DESIGN and proto["seed"] == seed
                and proto["acgn"] == COMMIT and proto["model_metadata"]["adapter_sha256"] == design["adapter_sha256"][arm]
            ):
                raise ValueError("Discarded evidence from a different run")
            seal(folder, seed_output / arm, model, mask, expected_counts=counts)
            print(f"Sealed {seed} {arm}: {read(folder / 'summary.json')['discoveries']} online discoveries", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("series", "run", "audit"))
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--audit-output", type=Path, help="Write the prompt replay separately when auditing a sealed arm")
    cli.add_argument("--counterexample-recovery", action="store_true",
                     help="After two typed timeouts, reject only on a concrete, same-endpoint SAT mismatch")
    cli.add_argument("--seed", type=int)
    cli.add_argument("--arm", choices=("rloo-all", "escape-all"))
    args = cli.parse_args()
    args.work, args.study, args.base = (path.resolve() for path in (args.work, args.study, args.base))
    design = registration(args.study)
    if args.stage == "series":
        series(args, design)
    else:
        run_one(args, design)
