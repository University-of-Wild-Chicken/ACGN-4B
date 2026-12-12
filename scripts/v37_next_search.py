#!/usr/bin/env python3
"""Run registered base or LoRA policies on the frozen v3.7 residual, with independent prompt replay."""
import time

INVOKED = time.monotonic()

import argparse
from collections import Counter
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from audit_pivot32 import require
from frontier_feedback_audit import replay_tokenizer
import frontier_model
from full_menu_series import FILES, run
from replicate import RECEIPT, ROOT, SEED, digest, read, validate_model
from residual_feedback_audit import check as replay_prompts
from residual_search import NativeSearch, run_residual
from rl.equality_explorer.exclusion_mutation import write_json
from v37_bank import CLASSES, COMMIT, NORMALIZER, RELEASE, STUDY as BASELINE
from v37_cpu import frontier_type
from v37_embargo import check as embargo
from v37_model import validated_index
from v37_next_native import validate
from v37_recovery_audit import POLICY
from v37_trained_search import shared_inputs
import v37_timeout

STUDY = ROOT / "evidence/v3.7/untuned-residual"
TRAINED = BASELINE.parent / "trained-multiseed"
EMBARGO = BASELINE.parent / "next-embargo"
DRIVER = Path(__file__).resolve()
REFERENCE = TRAINED / "seed-7494/rloo-all/protocol.json"
MATCHED = (
    "base_revision", "base_receipt_sha256", "retrieval", "bank_sha256",
    "bank_report_sha256", "bank_native_sha256", "decoder_sha256", "retrieval_sha256",
    "prompt_builder_sha256", "model_loader_sha256", "condition", "exclusion",
    "temperature", "context", "horizon", "pivot_reserve", "eos_ids", "policy_sha256",
    "packages", "cuda_runtime", "gpu", "strict_timeout_recovery_sha256",
)


def search_settings():
    """Bind the search protocol before any held-out generation, independently of the training recipe."""
    files = [
        DRIVER, Path(v37_timeout.__file__), ROOT / "scripts/v37_cpu.py",
        ROOT / "scripts/v37_model.py", ROOT / "scripts/v37_trained_search.py",
        ROOT / "scripts/residual_feedback_audit.py", ROOT / "scripts/frontier_feedback_audit.py",
        ROOT / "scripts/full_menu_series.py", ROOT / "scripts/replicate.py",
    ]
    return dict(
        base=read(RECEIPT)["repository"], revision=read(RECEIPT)["revision"],
        base_receipt_sha256=digest(RECEIPT),
        reference_protocol_sha256=digest(REFERENCE),
        embargo_sha256=digest(EMBARGO / "SHA256SUMS"),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
        batch_size=8, condition="frontier", exclusion="all-sampled",
        retrieval="source-first BM25", entries=733,
        temperature=0.8, horizon=96, pivot_reserve=144, context=2048,
        timeout_recovery_sha256=POLICY,
    )


def schedule(design):
    """An arm may be reused from a sealed study on old seeds and run only on new seeds here."""
    jobs = []
    arms = set(design["arms"])
    require(arms and all(re.fullmatch(r"[a-z0-9][a-z0-9-]*", a) for a in arms), "Bad arm name")
    seeds = design["seeds"]
    require(len(set(seeds)) == len(seeds) and all(7494 <= s <= 7499 for s in seeds), "Bad seeds")
    for seed, order in zip(seeds, design["pair_order"], strict=True):
        require(order and len(order) == len(set(order)) and set(order) <= arms, "Bad arm order")
        jobs.extend((seed, arm) for arm in order)
    counts = Counter(arm for _, arm in jobs)
    require(set(counts) == arms and min(counts.values()) >= 3, "Need at least three seeds per policy")
    return jobs


def registration(study):
    design = read(study / "design.json")
    schedule(design)
    require(
        ROOT / design["evaluation_baseline"] == BASELINE
        and design["baseline_sha256"] == read(TRAINED / "design.json")["baseline_sha256"]
        and design["release"]["commit"] == COMMIT
        and design["pipeline"] == "canonical-alloy-pipeline-v45-projected-support"
        and design["search"] == search_settings()
        and design["allocation_seed"] == SEED
        and design["draws_per_seed_arm"] == 5192
        and design["mutation_slots_per_seed_arm"] == 15576
        and design["residual_predicates"] == 409
        and design["human_residual_predicates"] == 217
        and design["larger_bounds"] == [[8, 3], [8, 4], [16, 4]]
        and digest(Path(v37_timeout.__file__)) == POLICY,
        "Changed release, protocol, or evaluation inputs",
    )
    for filename, checksum in design["baseline_sha256"].items():
        require(digest(BASELINE / filename) == checksum, f"Changed v3.7 handoff: {filename}")
    for name, checksum in read(REFERENCE)["source_sha256"].items():
        folder = "rl/equality_explorer" if name.startswith("exclusion_") else "scripts"
        require(digest(ROOT / folder / name) == checksum, f"Changed v3.7 search engine: {name}")
    validate(EMBARGO, design["search"]["embargo_sha256"])
    return design


def inputs(design):
    embargo(native=False)
    screen = shared_inputs(design, BASELINE)
    require(Counter(r["origin"] for r in screen.residual) == {"alloy4fun": 217, "synthetic": 192},
            "Frozen residual population differs")
    index, bank = validated_index(BASELINE)
    require(bank["build_report"]["entries"] == 733, "Wrong BM25 bank")
    return screen, index, bank


def policy_entry(spec):
    adapter = spec["adapter"]
    baseline = spec["training_baseline"]
    if adapter is None:
        require(baseline == "untuned", "A trained policy requires a checkpoint")
        return dict(
            adapter=None, training_baseline=baseline, adapter_algorithm="untuned",
            adapter_sha256=None, adapter_config_sha256=None, training_report_sha256=None,
            adapter_training_groups=0, adapter_updates=0, correctness_policy=None,
        )
    directory = ROOT / adapter
    require(directory.resolve().is_relative_to(ROOT) and baseline == "v3.7", "Bad adapter path or version")
    report_path = directory.parent / "report.json"
    report = read(report_path)
    require(
        report["complete"] and report["updates"] > 0
        and report["base_revision"] == read(RECEIPT)["revision"]
        and report["base_receipt_sha256"] == digest(RECEIPT)
        and report["adapter_sha256"] == digest(directory / "adapter_model.safetensors")
        and report["adapter_config_sha256"] == digest(directory / "adapter_config.json"),
        f"Checkpoint or training receipt mismatch: {adapter}",
    )
    return dict(
        adapter=adapter, training_baseline=baseline, adapter_algorithm=report["algorithm"],
        adapter_sha256=report["adapter_sha256"], adapter_config_sha256=report["adapter_config_sha256"],
        training_report_sha256=digest(report_path), adapter_updates=report["updates"],
        adapter_training_groups=report.get("groups", report["updates"]),
        correctness_policy=report.get("settings", {}).get("correctness_policy", "verified"),
    )


def registry(study, design, publish=False):
    entries = {arm: policy_entry(spec) for arm, spec in design["arms"].items()}
    expected = dict(
        design_sha256=digest(study / "design.json"), acgn_commit=COMMIT,
        driver_sha256=digest(DRIVER), base_receipt_sha256=digest(RECEIPT),
        embargo_sha256=design["search"]["embargo_sha256"], policies=entries,
    )
    path = study / "policies.json"
    if publish and not path.exists():
        tmp = path.with_suffix(".partial")
        with tmp.open("x") as stream:
            json.dump(expected, stream, indent=2, sort_keys=True)
            stream.write("\n")
        tmp.rename(path)
    require(read(path) == expected, "Changed registration or policy identity")
    return entries, digest(path)


def untuned_policy(args, index, bank_hash, started):
    """Use the exact frozen loader in evaluation mode with no PEFT initialization or weights."""
    import torch
    from rl.equality_explorer import qlora_train

    validate_model(args.base, download=False)
    revision = read(RECEIPT)["revision"]
    settings = SimpleNamespace(base=args.base, adapter=None, revision=revision, stage="evaluate")
    validated_s = time.monotonic() - started
    offset = time.monotonic() - INVOKED
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    model, tokenizer, info = qlora_train.load_model(settings, digest(RECEIPT))
    model.eval()
    end.record()
    end.synchronize()
    require(
        not info["adapter_target_names"] and not info["adapter_targets"]
        and not info["trainable_parameters"] and not any("lora_" in name for name, _ in model.named_parameters()),
        "Untuned Qwen must have no adapter and no trainable parameters",
    )
    policy = frontier_model.FrontierPolicy(
        model, tokenizer, index, True, args.exclusion, args.search_seed,
    )
    meta = dict(
        condition=args.condition, base_revision=revision, base_receipt_sha256=digest(RECEIPT),
        adapter_sha256=None, adapter_updates=0, adapter_algorithm="untuned", adapter_training_groups=0,
        adapter_report_sha256=None, correctness_policy=None, model_info=info,
        retrieval="source-first BM25", bank_sha256=bank_hash,
        decoder_sha256=digest(ROOT / "rl/equality_explorer/exclusion_decode.py"),
        retrieval_sha256=digest(ROOT / "rl/equality_explorer/rewrite_retrieval.py"),
        prompt_builder_sha256=digest(ROOT / "rl/equality_explorer/hybrid_neural.py"),
        model_loader_sha256=digest(Path(qlora_train.__file__)),
        packages={n: version(n) for n in ("torch", "transformers", "peft", "bitsandbytes")},
        cuda_runtime=torch.version.cuda, policy_sha256=digest(Path(frontier_model.__file__)),
        gpu=info["device"], temperature=frontier_model.TEMPERATURE, context=frontier_model.CONTEXT,
        horizon=frontier_model.HORIZON, pivot_reserve=frontier_model.PIVOT_RESERVE,
        gpu_allocation_start_offset_s=offset, validation_wall_s=validated_s,
        startup_wall_s=time.monotonic() - started, startup_gpu_s=begin.elapsed_time(end) / 1000,
        gpu_seconds_definition=read(REFERENCE)["model_metadata"]["gpu_seconds_definition"],
        exclusion=args.exclusion, eos_ids=sorted(policy.stops),
    )
    return policy, meta


def policy_for(args, index, bank, entry, registry_sha, started):
    bank_hash = bank["build_report"]["index_sha256"]
    if args.adapter is None:
        policy, meta = untuned_policy(args, index, bank_hash, started)
    else:
        policy, meta = frontier_model.load_policy(args, index, bank_hash, started, INVOKED)
    meta.update(
        training_baseline=entry["training_baseline"], policy_registry_sha256=registry_sha,
        adapter_config_sha256=entry["adapter_config_sha256"],
        training_report_sha256=entry["training_report_sha256"],
        bank_report_sha256=digest(BASELINE / "retrieval/training-bank.json"),
        bank_native_sha256=bank["native_sha256"],
        strict_timeout_recovery="double typed timeout; reject only on a scope-3 SAT counterexample",
        strict_timeout_recovery_sha256=POLICY,
    )
    check_model(meta, entry, registry_sha)
    return policy, meta


def check_model(metadata, entry, registry_sha):
    previous = read(REFERENCE)["model_metadata"]
    mismatches = [k for k in MATCHED if metadata[k] != previous[k]]
    require(not mismatches, f"Different decoder, retrieval, or timeout policy: {mismatches}")
    require(
        metadata["policy_registry_sha256"] == registry_sha
        and all(metadata[k] == v for k, v in entry.items() if k != "adapter")
        and metadata["adapter_report_sha256"] == entry["training_report_sha256"],
        "Loaded policy does not match the registered weights",
    )
    if entry["adapter"] is None:
        info = metadata["model_info"]
        require(info["quantized_linears"] > 0 and not info["adapter_target_names"]
                and not info["adapter_targets"] and not info["trainable_parameters"],
                "Unexpected adapter, trainable parameters or quantization")


def check_protocol(study, folder, seed, arm, entry, registry_sha):
    proto = read(folder / "protocol.json")
    expected = read(REFERENCE)
    # Every other field, including the CPU handoff, allocation, cadence and historical search
    # source hashes, must match the single v3.7-trained reference protocol byte for byte.
    expected.update(
        arm=arm, seed=seed, registered_protocol_sha256=digest(study / "design.json"),
        multiseed_runner_sha256=digest(DRIVER), model_metadata=proto["model_metadata"],
    )
    require(proto == expected, f"Residual search differs from the v3.7 protocol at {seed}/{arm}")
    check_model(proto["model_metadata"], entry, registry_sha)


def name_arm(raw, folder, arm):
    """The frozen writer knows only historical arm names. Preserve the raw ledger and change the label only."""
    proto, summary = read(raw / "protocol.json"), read(raw / "summary.json")
    original = proto["arm"]
    require(
        original == summary["arm"] and summary["complete"] and summary["complete_dataset"]
        and summary["protocol_sha256"] == digest(raw / "protocol.json")
        and summary["draws_sha256"] == digest(raw / "draws.jsonl.gz")
        and proto["allocation_sha256"] == digest(raw / "allocation.json"),
        "Incomplete or altered raw ledger",
    )
    require(not folder.exists(), f"Choose a fresh output directory: {folder}")
    with TemporaryDirectory(dir=folder.parent) as tmp:
        part = Path(tmp) / arm
        part.mkdir()
        shutil.copyfile(raw / "allocation.json", part / "allocation.json")
        write_json(part / "protocol.json", {**proto, "arm": arm})
        with gzip.open(raw / "draws.jsonl.gz", "rt") as source, gzip.open(
            part / "draws.jsonl.gz", "xt", compresslevel=3,
        ) as output:
            count = 0
            for row in map(json.loads, source):
                require(row["arm"] == original, "Unexpected arm in raw ledger")
                row["arm"] = arm
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=output)
                count += 1
        require(summary["slots"] == count, "Wrong ledger length")
        summary.update(arm=arm, draws_sha256=digest(part / "draws.jsonl.gz"),
                       protocol_sha256=digest(part / "protocol.json"))
        write_json(part / "summary.json", summary)
        part.rename(folder)


def run_one(args, data, entry, registry_sha):
    started = time.monotonic()
    screen, index, bank = data
    registration_sha = digest(args.study / "design.json")
    folder = args.work / f"seed-{args.seed}" / args.arm
    if args.stage == "run":
        require(not folder.resolve().is_relative_to(args.study), "Use a separate temporary directory")
        raw = folder.with_suffix(".raw")
        require(not raw.exists() and not folder.exists(), f"Choose a fresh search directory: {folder}")
        params = SimpleNamespace(
            condition="frontier", exclusion="all-sampled",
            adapter=ROOT / entry["adapter"] if entry["adapter"] else None,
            base=args.base, search_seed=args.seed, limit=None, output=raw, batch_size=8,
        )
        policy, meta = policy_for(params, index, bank, entry, registry_sha, started)
        engine = v37_timeout.guard_frontier(frontier_type(args.seed))
        runtime = NativeSearch(RELEASE, CLASSES, NORMALIZER, engine, registration_sha, DRIVER)
        run_residual(params, policy, screen, meta, INVOKED, runtime=runtime)
        name_arm(raw, folder, args.arm)
    check_protocol(args.study, folder, args.seed, args.arm, entry, registry_sha)
    if args.stage == "audit":
        tokenizer, stops = replay_tokenizer(args.base)
        result = replay_prompts(screen, folder, tokenizer, stops, index=index, registration=registration_sha)
        target = args.audit_output or folder / "prompt-audit.json"
        if target.exists():
            require(read(target) == result, "Prompt or exclusion-mask replay disagrees")
        else:
            write_json(target, result)
        print(result, flush=True)


def seal_arm(folder, target, screen):
    summary = read(folder / "summary.json")
    audit = read(folder / "prompt-audit.json")
    proto = read(folder / "protocol.json")
    require(
        summary["complete"] and summary["complete_dataset"] and audit["complete"]
        and summary["arm"] == proto["arm"] == audit["arm"] == folder.name
        and summary["inputs"] == len(screen.residual) == 409
        and summary["model_draws"] == audit["neural_draws"] == 5192
        and summary["slots"] == 20768 and audit["repeated_bodies"] == 0
        and summary["draws_sha256"] == audit["draws_sha256"] == digest(folder / "draws.jsonl.gz")
        and summary["protocol_sha256"] == digest(folder / "protocol.json")
        and proto["allocation_sha256"] == digest(folder / "allocation.json")
        and read(folder / "allocation.json") == [
            dict(id=r["id"], input_key=r["input_key"], draws=screen.budgets[r["input_key"]])
            for r in screen.residual
        ],
        "Incomplete or mismatched search, prompt replay or device accounting",
    )
    checksums = "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(FILES))
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / target.name
            part.mkdir()
            for name in FILES:
                shutil.copyfile(folder / name, part / name)
            (part / "SHA256SUMS").write_text(checksums)
            validate(part)
            part.rename(target)
    require((target / "SHA256SUMS").read_text() == checksums, "Archive differs from the working ledger")
    validate(target)


def series(args, design, screen, entries, registry_sha):
    require(not args.work.is_relative_to(args.study), "Use separate archive and temporary directories")
    for seed, arm in schedule(design):
        folder = args.work / f"seed-{seed}" / arm
        folder.parent.mkdir(parents=True, exist_ok=True)
        opts = ["--base", args.base, "--study", args.study, "--work", args.work,
                "--arm", arm, "--seed", seed]
        if not (folder / "summary.json").exists():
            run(DRIVER.name, ["run", *opts], folder.with_suffix(".log"))
        if not (folder / "prompt-audit.json").exists():
            run(DRIVER.name, ["audit", *opts], folder.with_suffix(".audit.log"))
        check_protocol(args.study, folder, seed, arm, entries[arm], registry_sha)
        seal_arm(folder, args.study / f"seed-{seed}" / arm, screen)
        print(f"Sealed {seed}/{arm} after prompt, allocation and all-sampled mask replay", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "prepare", "series", "run", "audit"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm")
    args = parser.parse_args()
    args.study = args.study.resolve()
    args.work = (args.work or ROOT / "build/v3.7-next" / args.study.name).resolve()
    for directory in (args.study, args.work):
        for sealed in (BASELINE, TRAINED, ROOT / "evidence/v3.6"):
            require(not directory.is_relative_to(sealed), "Historical evidence is read-only")
    design = registration(args.study)
    data = inputs(design)
    if args.stage == "check":
        print(f"Verified 409 CPU misses, 733 training examples, {len(schedule(design))} runs at 5,192 draws each")
        return
    entries, registry_sha = registry(args.study, design, publish=args.stage == "prepare")
    if args.stage == "prepare":
        print(f"Registered {len(entries)} policies before evaluation: {registry_sha}")
        return
    if args.base is None:
        parser.error("--base is required for GPU evaluation and prompt replay")
    args.base = args.base.resolve()
    if args.stage == "series":
        series(args, design, data[0], entries, registry_sha)
    else:
        if (args.seed, args.arm) not in schedule(design):
            parser.error("Choose a registered --seed and --arm")
        run_one(args, data, entries[args.arm], registry_sha)


if __name__ == "__main__":
    main()
