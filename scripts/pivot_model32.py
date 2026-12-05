#!/usr/bin/env python3
"""Extend the archived eight direct-RLVR proposals with independently seeded open model draws."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from replicate import (CLASSES, NORMALIZER, RECEIPT, RELEASE, ROOT, SEED, SEMANTIC, digest,
                       jsonl, prepare, read, validate_model)
from pivot_search32 import MATCHED, read_input_rows
from rl.equality_explorer import qlora_train, transfer_check
from rl.equality_explorer.exclusion_mutation import write_json
from rl.equality_explorer.exclusion_oracle import ExclusionOracle
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import build_references, checked_native
from rl.equality_explorer.train import stable_seed
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

BUDGET = 32
PREFIX = 8
CUTOFFS = (1, 4, 8, 16, 32)


def seeds_for(row):
    prefix = stable_seed(SEED, "qlora-heldout", row["id"])
    if row["sampling_seed"] != prefix:
        raise ValueError("Sampling seed differs from the archived seed")
    return [prefix] * PREFIX + [stable_seed(SEED, "direct-rlvr-v36-at32", row["input_key"], n)
                                for n in range(PREFIX + 1, BUDGET + 1)]


def check_seeds(schedule):
    streams = [s for row in schedule for s in seeds_for(row)[PREFIX - 1:]]
    if len(set(streams)) != len(streams):
        raise ValueError("A model RNG stream is reused")


def draw_batch(model, tokenizer, prompt, settings, seeds):
    """Use the pinned HF categorical decoder and a separate CUDA generator for each sequence."""
    import torch

    device = model.get_input_embeddings().weight.device
    streams = [torch.Generator(device=device).manual_seed(seed) for seed in seeds]
    original = torch.multinomial
    steps = 0

    def categorical(weights, num_samples):
        nonlocal steps
        if (num_samples != 1 or weights.ndim != 2 or weights.shape[0] != len(streams)
                or weights.device != device):
            raise ValueError("Unexpected sampling operation in the pinned HF decoder")
        steps += 1
        return torch.stack([original(row, 1, generator=stream) for row, stream in zip(weights, streams, strict=True)])

    # qlora_train.sample calls the pinned HF decoder in this single-threaded
    # inference process. Keep its logits processors and stop rules and supply
    # independent RNGs at its categorical sampling operation.
    with patch.object(torch, "multinomial", categorical):
        texts, tokens, stopped, _ = qlora_train.sample(
            model, tokenizer, prompt, settings, seeds[0], record_probs=False)
    if steps != max(map(len, tokens)):
        raise ValueError("Independent sampler did not service every decoded token step")
    return texts, tokens, stopped


def frozen_rows():
    gen_report = read(MATCHED / "generated/direct/report.json")
    return read_input_rows(MATCHED / "generated/direct/candidates.jsonl.gz", gen_report["ledger_sha256"])


def validate_row(group, schedule, prefix):
    if (group["id"], group["input_key"]) != (schedule["id"], schedule["input_key"]):
        raise ValueError("Model input/order changed")
    if (prefix["id"], prefix["input_key"], prefix["seed"]) != (
            group["id"], group["input_key"], schedule["sampling_seed"]):
        raise ValueError("Archived input, key or seed changed")
    if group["seeds"] != seeds_for(schedule):
        raise ValueError("Incorrect per-draw RNG schedule")
    for field in ("candidates", "token_ids", "stopped"):
        if len(group[field]) != BUDGET or group[field][:PREFIX] != prefix[field]:
            raise ValueError("Archived prefix or model budget differs")
    if any(not 1 <= len(tokens) <= 96 for tokens in group["token_ids"]):
        raise ValueError("Invalid model completion length")


def make_protocol(args, schedule):
    gen = read(MATCHED / "generated/direct/report.json")
    parent = read(MATCHED / "training/direct/report.json")
    scored = read(MATCHED / "scored/direct/summary.json")
    verify_build(CLASSES, NORMALIZER, RELEASE)
    data = args.work / "cohort/dataset/examples.jsonl"
    if not (len(schedule) == gen["inputs"] == scored["inputs"] == 649 and len({r["input_key"] for r in schedule}) == 649
            and scored["attempts_per_input"] == gen["settings"]["samples"] == PREFIX
            and scored["acgn_commit"] == read(ROOT / "deps/acgn.json")["commit"]
            and digest(CLASSES.parent / "build.json") == scored["verifier_build_sha256"]
            and digest(NORMALIZER / "build.json") == scored["normalizer_sha256"]
            and digest(data) == gen["dataset_sha256"] == scored["data_sha256"]
            and parent["updates"] == 706 and parent["complete"] and gen["complete"] and scored["complete"]
            and parent["adapter_sha256"] == gen["parent_adapter_sha256"]
            and digest(Path(qlora_train.__file__)) == gen["trainer_sha256"]
            and digest(RECEIPT) == gen["base_receipt_sha256"]):
        raise ValueError("Frozen source, prefix or checkpoint mismatch")
    check_seeds(schedule)
    return dict(inputs=len(schedule), budget=BUDGET, charged_prefix=PREFIX, fresh_draws=len(schedule)*(BUDGET-PREFIX),
                seed=SEED, stream="stable_seed(7493, 'direct-rlvr-v36-at32', input_key, ordinal) for ordinals 9-32",
                generation="Open sampling from the pinned eight-sequence decoder with one CUDA multinomial RNG per extension row",
                source_sha256=digest(Path(__file__)), trainer_sha256=gen["trainer_sha256"],
                schedule_sha256=digest(args.work / "schedules/heldout.jsonl"), data_sha256=gen["dataset_sha256"],
                base_revision=gen["base_revision"], adapter_sha256=parent["adapter_sha256"],
                base_receipt_sha256=gen["base_receipt_sha256"], adapter_config_sha256=parent["adapter_config_sha256"],
                acgn_commit=scored["acgn_commit"], verifier_build_sha256=scored["verifier_build_sha256"],
                normalizer_build_sha256=scored["normalizer_sha256"], model_prefix_sha256=gen["ledger_sha256"],
                prefix_draws_sha256=scored["draws_sha256"], temperature=gen["settings"]["temperature"],
                max_new_tokens=gen["settings"]["max_new_tokens"], max_length=gen["settings"]["max_length"],
                open_loop=True)


def generate(args, protocol, schedule):
    import torch
    validate_model(args.base, False)
    model_file = args.adapter / "adapter_model.safetensors"
    if digest(model_file) != protocol["adapter_sha256"] or digest(args.adapter/"adapter_config.json") != protocol["adapter_config_sha256"]:
        raise ValueError("The supplied adapter differs from the matched direct RLVR checkpoint")
    old = read(MATCHED / "generated/direct/report.json")
    runtime = {name: version(name) for name in old["runtime"]}
    if runtime != old["runtime"]:
        raise ValueError(f"Use the pinned generation runtime: {old['runtime']}")
    settings = SimpleNamespace(**{**old["settings"], "base": args.base, "adapter": args.adapter})
    model, tokenizer, info = qlora_train.load_model(settings, protocol["base_receipt_sha256"])
    if info != old["info"]:
        raise ValueError("Loaded device, quantization or model structure differs from the archived direct evaluation")
    prefix_rows = frozen_rows()
    chunks = args.output / "generated-inputs"
    chunks.mkdir(exist_ok=True)
    duplicate_blocks = []
    with (args.output / "generated.partial").open("w") as ledger:
        for i, (row, prefix) in enumerate(zip(schedule, prefix_rows, strict=True), 1):
            checkpoint = chunks / (row["input_key"] + ".json")
            if checkpoint.exists():
                group = read(checkpoint)
            else:
                seeds = seeds_for(row)
                group = dict(id=row["id"], input_key=row["input_key"], seeds=seeds,
                             candidates=list(prefix["candidates"]), token_ids=list(prefix["token_ids"]),
                             stopped=list(prefix["stopped"]))
                prompt = qlora_train.prompt_tokens(tokenizer, row)
                for start in range(PREFIX, BUDGET, PREFIX):
                    texts, tokens, stopped = draw_batch(model, tokenizer, prompt, settings, seeds[start:start + PREFIX])
                    group["candidates"].extend(texts)
                    group["token_ids"].extend(tokens)
                    group["stopped"].extend(stopped)
                validate_row(group, row, prefix)
                write_json(checkpoint, group)
            validate_row(group, row, prefix)
            blocks = [group["token_ids"][j:j + PREFIX] for j in range(0, BUDGET, PREFIX)]
            for j in range(1, len(blocks)):
                if blocks[j] in blocks[:j]:
                    duplicate_blocks.append(dict(id=row["id"], extension_block=j))
            print(json.dumps(group, separators=(",", ":"), allow_nan=False), file=ledger)
            if i == 1 or i % 24 == 0:
                print(f"Generated {i}/{len(schedule)} inputs", flush=True)
    final = args.output / "generated.jsonl"
    (args.output / "generated.partial").replace(final)
    write_json(args.output / "generation.json",
               dict(complete=True, inputs=len(schedule), charged_draws=len(schedule)*BUDGET,
                    independent_extension_seeds=len(schedule)*(BUDGET-PREFIX), prefix_group_seeds=len(schedule),
                    seed_collisions=0, identical_eight_output_blocks=duplicate_blocks,
                    runtime=runtime, device=info["device"], peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                    protocol_sha256=digest(args.output/"protocol.json"), ledger_sha256=digest(final)))


def score(args, protocol, schedule):
    gen = read(args.output / "generation.json")
    proposals = args.output / "generated.jsonl"
    if not gen["complete"] or digest(proposals) != gen["ledger_sha256"] or gen["protocol_sha256"] != digest(args.output/"protocol.json"):
        raise ValueError("Generation must finish with this protocol before scoring")
    old = read_input_rows(MATCHED / "scored/direct/draws.jsonl.gz", protocol["prefix_draws_sha256"])
    previous = {(d["input_key"], d["ordinal"]): d for d in old}
    counts = {k: Counter() for k in CUTOFFS}
    ambiguous = set()
    verified = set()
    with ExitStack() as stack:
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        bigger = transfer_check.Worker(transfer_check.build(temp, RELEASE), 60)
        stack.callback(bigger.close)
        refs = build_references(schedule, args.work/"cohort/dataset/examples.jsonl", norm)
        write_json(args.output/"references.json", refs)
        out = stack.enter_context((args.output / "draws.partial").open("w"))
        for i, (row, prefix, group) in enumerate(zip(schedule, frozen_rows(), jsonl(proposals), strict=True), 1):
            key = row["input_key"]
            validate_row(group, row, prefix)

            @lru_cache(maxsize=None)
            def native(candidate):
                return checked_native(strict, row, candidate, SEMANTIC)

            def transfer(_, candidate):
                request = {**row, "candidate": candidate}
                checks = bigger.check(request)["checks"]
                if any(c["status"] in {"TIMEOUT", "ERROR"} for c in checks):
                    checks = bigger.check(request)["checks"]
                return checks

            oracle = ExclusionOracle([row], {key: refs[key]}, lambda _, c: native(c), norm.normalize, transfer, budget=BUDGET)
            for j, (candidate, stream) in enumerate(zip(group["candidates"], group["seeds"], strict=True), 1):
                ack = oracle.score(dict(id=row["id"], input_key=key, candidate=candidate, seed=stream, ordinal=j))
                ack.update(arm="direct", stage="model")
                if j <= PREFIX:
                    archived = previous[key, j]
                    if (candidate, ack["typed"], ack["normalized_candidate"], ack["discovery"]) != (
                            archived["candidate"], archived["verification"]["typed"], archived["normalized_candidate"], archived["discovery"]):
                        raise ValueError(f"Archived v3.6 decision differs at {key} {j}")
                print(json.dumps(ack, allow_nan=False), file=out)
                if ack["possible_discovery"]:
                    ambiguous.add((key, ack["normalized_candidate"]))
                if ack["discovery"]:
                    verified.add((key, ack["normalized_candidate"]))
                for k in CUTOFFS:
                    if j <= k:
                        counts[k].update(draws=1, discoveries=int(ack["discovery"]), typed=int(ack["typed"]),
                                         typed_repeats=int(ack["typed"] and not ack["first_output"]))
                    if k == j:
                        counts[k]["hits"] += int(bool(oracle.histories[key].found))
            if i == 1 or i % 64 == 0:
                print(f"Scored {i}/{len(schedule)} inputs", flush=True)
    ledger = args.output/"draws.jsonl"
    (args.output/"draws.partial").replace(ledger)
    write_json(args.output/"summary.json", dict(complete=True, inputs=len(schedule), cutoffs=counts,
               unresolved_additional_pairs=len(ambiguous-verified), references_sha256=digest(args.output/"references.json"),
               generation_sha256=gen["ledger_sha256"], draws_sha256=digest(ledger), protocol_sha256=digest(args.output/"protocol.json")))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("generate", "score", "all"))
    for name in ("work", "output", "base", "adapter"):
        cli.add_argument("--" + name, type=Path, required=name in {"work", "output"})
    args = cli.parse_args()
    if args.stage != "score" and not (args.base and args.adapter):
        cli.error("Generation requires --base and --adapter")
    prepare(args.work)
    schedule = list(jsonl(args.work/"schedules/heldout.jsonl"))
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output/"writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = make_protocol(args, schedule)
        receipt = args.output/"protocol.json"
        if receipt.exists() and read(receipt) != protocol:
            raise ValueError("Different protocol already occupies this directory")
        write_json(receipt, protocol)
        if args.stage != "score":
            generate(args, protocol, schedule)
        if args.stage != "generate":
            score(args, protocol, schedule)


if __name__ == "__main__":
    main()
