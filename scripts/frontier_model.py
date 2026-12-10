#!/usr/bin/env python3
"""Run live BM25-assisted Qwen draws from the original input or its verified frontier."""
import time

PROCESS_STARTED = time.monotonic()

import argparse
from functools import lru_cache
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from types import SimpleNamespace

from replicate import RECEIPT, ROOT, SEED, digest, jsonl, prepare, read, validate_model
from rl.equality_explorer.rewrite_retrieval import RewriteIndex
from rl.equality_explorer.train import stable_seed

BANK = ROOT / "evidence/v3.6/initial-bank.jsonl.gz"
BANK_REPORT = ROOT / "evidence/v3.6/training-bank.json"
CONTEXT = 2048
HORIZON = 96
TEMPERATURE = 0.8
PIVOT_RESERVE = 144


def load_index(schedule, bank=BANK, bank_report=BANK_REPORT):
    raw = gzip.decompress(bank.read_bytes())
    report = read(bank_report)["build_report"]
    if sha256(raw).hexdigest() != report["index_sha256"]:
        raise ValueError("Training bank differs from its verified receipt")
    entries = [json.loads(line) for line in raw.splitlines()]
    if len(entries) != report["entries"]:
        raise ValueError("Incomplete training bank")
    held_keys = {r["input_key"] for r in schedule}
    held_groups = {r["group"] for r in schedule}
    if any(e["group"] in held_groups or e["input_key"] in held_keys for e in entries):
        raise ValueError("Held-out input or group in the retrieval bank")
    return RewriteIndex(entries)


class FrontierPolicy:
    def __init__(self, model, tokenizer, index, condition, exclusion="discoveries", search_seed=SEED):
        # Direct users of this class include the archived discovery-only prompt auditor.
        if exclusion not in {"discoveries", "all-sampled"}:
            raise ValueError("Unknown completion exclusion policy")
        self.model = model
        self.tokenizer = tokenizer
        self.index = index
        self.condition = condition
        self.search_seed = search_seed
        self.open_prompts = {}
        self.bodies = {}
        self.spellings = {}
        self.exclusion_policy = exclusion
        self.sampled = {}
        self.batch_number = 0
        stops = model.generation_config.eos_token_id
        self.stops = {stops} if isinstance(stops, int) else set(stops or ())
        self.stops.add(tokenizer.eos_token_id)

    def original(self, row):
        from rl.equality_explorer.hybrid_neural import make_prompt
        key = row["input_key"]
        if key not in self.open_prompts:
            retrieval = dict(id=row["id"], input_key=key, examples=self.index.search(row))
            ids, examples = make_prompt(self.tokenizer, row, retrieval, CONTEXT, HORIZON)
            self.open_prompts[key] = (ids, examples, retrieval)
        return self.open_prompts[key]

    def prompt(self, row, history, chosen, slot):
        from rl.equality_explorer.hybrid_neural import make_prompt
        ids, examples, retrieval = self.original(row)
        width = min(CONTEXT - HORIZON, len(ids) + PIVOT_RESERVE)
        if not self.condition or not history:
            return ids, examples, width, None
        prior = {entry["key"]: entry for entry in history}
        if any(not 0 < entry["slot"] < slot for entry in history):
            raise ValueError("Frontier contains a pivot from the wrong slot")
        candidates = dict.fromkeys([chosen["key"], *(e["key"] for e in reversed(history))])
        for key in candidates:
            parent = prior.get(key)
            if parent is None:
                continue
            source = (row["source"] + "\n\nA previous search step verified this equivalent predicate:\n"
                      + parent["candidate"] + "\nRewrite this equivalent predicate into a different form. "
                      "Return a single predicate equivalent to the original.")
            try:
                updated, shown = make_prompt(self.tokenizer, {**row, "source": source}, retrieval,
                                            width + HORIZON, HORIZON)
            except ValueError as error:
                if str(error) not in {"No retrieved example fits the registered context", "Prompt exceeds context"}:
                    raise
                continue
            if shown == examples:
                return updated, shown, width, parent
        # Preserve both the original predicate and the same BM25 demonstrations in each arm.
        return ids, examples, width, None

    @lru_cache(maxsize=16384)
    def encode(self, text):
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def observe(self, draw):
        key = draw["input_key"]
        if draw["stage"] == "model":
            gen = draw["generation"]
            tokens = gen["token_ids"]
            body = tuple(tokens[:-1] if gen["stopped"] else tokens)
            if self.exclusion_policy == "all-sampled":
                if (gen["stopped"] and (not tokens or tokens[-1] not in self.stops)
                        or not gen["stopped"] and len(body) != HORIZON
                        or len(tokens) > HORIZON or any(token in self.stops for token in body)):
                    raise ValueError("Invalid sampled token path or stopping condition")
                sampled = self.sampled.setdefault(key, {})
                if body in sampled:
                    raise ValueError("Repeated a previously sampled token body")
                sampled[body] = draw["ordinal"]
        normalized = draw["normalized_candidate"]
        if normalized is None:
            return
        spelling = draw["candidate"]
        self.spellings.setdefault((key, normalized), {}).setdefault(spelling, draw["ordinal"])
        if draw["stage"] == "model":
            self.bodies.setdefault((key, spelling), {}).setdefault(body, draw["ordinal"])

    def exclusion(self, key, history, *, with_receipt=False):
        from rl.equality_explorer.exclusion_decode import CompletionHistory
        from rl.equality_explorer.hybrid_neural import prompt_digest
        paths, maskable_keys, sources = set(), set(), []
        for found in history:
            norm = found["key"]
            spellings = self.spellings.get((key, norm), {found["candidate"]: found["slot"]})
            for spelling, first_slot in sorted(spellings.items(), key=lambda item: item[1]):
                sampled = self.bodies.get((key, spelling), {})
                eligible = [body for body in (self.encode(spelling), *sampled) if len(body) <= HORIZON]
                paths.update(eligible)
                if eligible:
                    maskable_keys.add(norm)
                sources.append([norm, first_slot, sorted(sampled.values())])
        extra = {}
        if self.exclusion_policy == "all-sampled":
            sampled = self.sampled.get(key, {})
            extra = dict(sampled_source_slots=sorted(sampled.values()), extra_sampled_paths=len(sampled.keys() - paths))
            paths.update(sampled)
        blocked = CompletionHistory(HORIZON)
        for path in paths:
            blocked.add(path)
        if with_receipt:
            return blocked, dict(mask_sources=sources, masked_keys=len(maskable_keys),
                                 blocked_token_sequences=len(paths), blocked_tokens_sha256=prompt_digest(sorted(paths)),
                                 **extra)
        return blocked

    def generate(self, record, verified_history, chosen_parent, model_ordinal, slot):
        return self.generate_many([(record, verified_history, chosen_parent, model_ordinal, slot)])[0]

    def generate_many(self, requests):
        import torch
        from rl.equality_explorer.exclusion_decode import draw_batch
        from rl.equality_explorer.hybrid_neural import prompt_digest
        self.batch_number += 1
        prompts, widths, banned, receipts = [], [], [], []
        for row, history, chosen, ordinal, slot in requests:
            key = row["input_key"]
            body, examples, width, parent = self.prompt(row, history, chosen, slot)
            blocked, exclusions = self.exclusion(key, history, with_receipt=True)
            prompts.append(body)
            widths.append(width)
            banned.append(blocked)
            receipts.append(dict(seed=stable_seed(self.search_seed, "frontier-bm25-v1", key, ordinal),
                                 prompt_sha256=prompt_digest(body), prompt_tokens=len(body),
                                 bm25_example_ids=examples, known_pivots=len(history),
                                 conditioning_parent_key=parent["key"] if parent else None,
                                 conditioning_parent_slot=parent["slot"] if parent else 0,
                                 conditioning_parent_depth=parent["depth"] if parent else 0,
                                 model_ordinal=ordinal, decoder_batch=self.batch_number, **exclusions))
        padded_width = max(widths)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = time.monotonic()
        begin.record()
        predictions = draw_batch(self.model, self.tokenizer, prompts, banned, [r["seed"] for r in receipts],
                                 HORIZON, TEMPERATURE, self.stops, padded_width=padded_width)
        end.record()
        end.synchronize()
        decoder_wall_s = time.monotonic() - start
        batch_gpu_s = begin.elapsed_time(end) / 1000.0
        for receipt, blocked, (tokens, stopped, candidate) in zip(receipts, banned, predictions, strict=True):
            body = tuple(tokens[:-1] if stopped else tokens)
            if blocked.contains(body):
                raise ValueError("Qwen repeated a blocked token sequence")
            receipt.update(candidate=candidate, token_ids=tokens, stopped=stopped, padded_width=padded_width,
                           batch_size=len(requests), batch_gpu_s=batch_gpu_s, batch_decoder_wall_s=decoder_wall_s,
                           gpu_s=batch_gpu_s / len(requests))
        return receipts


def load_policy(args, index, bank_sha256, started, invoked):
    import torch
    from rl.equality_explorer import qlora_train
    validate_model(args.base, download=False)
    adapter = read(args.adapter.parent / "report.json")
    revision = read(RECEIPT)["revision"]
    settings = SimpleNamespace(base=args.base, adapter=args.adapter, revision=revision, stage="evaluate")
    validated_s = time.monotonic() - started
    gpu_allocation_start_offset_s = time.monotonic() - invoked
    gpu_begin, gpu_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    gpu_begin.record()
    model, tokenizer, info = qlora_train.load_model(settings, digest(RECEIPT))
    model.eval()
    gpu_end.record()
    gpu_end.synchronize()
    policy = FrontierPolicy(model, tokenizer, index, args.condition == "frontier", args.exclusion, args.search_seed)
    metadata = dict(condition=args.condition, base_revision=revision, base_receipt_sha256=digest(RECEIPT),
                    adapter_sha256=adapter["adapter_sha256"], adapter_updates=adapter["updates"],
                    adapter_algorithm=adapter.get("algorithm", "historical sequential policy gradient"),
                    adapter_training_groups=adapter.get("groups", adapter["updates"]),
                    adapter_report_sha256=digest(args.adapter.parent / "report.json"),
                    retrieval="source-first BM25", bank_sha256=bank_sha256,
                    decoder_sha256=digest(ROOT / "rl/equality_explorer/exclusion_decode.py"),
                    retrieval_sha256=digest(ROOT / "rl/equality_explorer/rewrite_retrieval.py"),
                    prompt_builder_sha256=digest(ROOT / "rl/equality_explorer/hybrid_neural.py"),
                    model_loader_sha256=digest(Path(qlora_train.__file__)),
                    packages={name: version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
                    cuda_runtime=torch.version.cuda,
                    policy_sha256=digest(Path(__file__)), gpu=info["device"], temperature=TEMPERATURE,
                    context=CONTEXT, horizon=HORIZON, pivot_reserve=PIVOT_RESERVE,
                    gpu_allocation_start_offset_s=gpu_allocation_start_offset_s,
                    validation_wall_s=validated_s, startup_wall_s=time.monotonic() - started,
                    startup_gpu_s=gpu_begin.elapsed_time(gpu_end) / 1000.0,
                    gpu_seconds_definition="CUDA stream elapsed during generation, divided equally among batch members. "
                                           "Startup is measured separately.")
    metadata.update(exclusion=args.exclusion, eos_ids=sorted(policy.stops),
                    correctness_policy=adapter.get("settings", {}).get("correctness_policy", "verified"))
    return policy, metadata


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--adapter", type=Path, required=True, help="Adapter with a completed training report")
    cli.add_argument("--condition", choices=["open", "frontier"], required=True)
    cli.add_argument("--exclusion", choices=["all-sampled", "discoveries"], default="all-sampled",
                     help="Mask every sampled token body, or replay the archived discovery-only policy")
    cli.add_argument("--residual-screen", type=Path,
                     help="Continue only inputs without a verified hit in a completed 32-slot symbolic-multi run")
    cli.add_argument("--full-root", type=Path, help="Also continue the verified uncapped root-menu CPU screen")
    cli.add_argument("--search-seed", type=int, default=SEED, help="Neural and symbolic continuation seed; allocation stays fixed")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int, help="Optional smaller cohort for a smoke run")
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    if (args.limit is not None and not 1 <= args.limit <= 649) or not 1 <= args.batch_size <= 649:
        cli.error("--limit and --batch-size must be between 1 and 649")
    if args.output.exists():
        cli.error("choose a fresh --output directory")
    if args.full_root and not args.residual_screen:
        cli.error("--full-root requires the preceding --residual-screen")
    if args.search_seed != SEED and not args.full_root:
        cli.error("changing the continuation seed requires the complete CPU handoff")
    from frontier_search import run
    started = time.monotonic()
    prepare(args.work)
    schedule = list(jsonl(args.work / "schedules/heldout.jsonl"))
    screen = None
    if args.residual_screen:
        from residual_search import load_screen
        screen = load_screen(args.residual_screen, schedule)
        if args.full_root:
            from full_menu_screen import continue_screen
            screen = continue_screen(screen, args.full_root)
    index = load_index(schedule)
    policy, metadata = load_policy(args, index, read(BANK_REPORT)["build_report"]["index_sha256"], started, PROCESS_STARTED)
    arm = "bm25-" + args.condition
    if metadata["adapter_algorithm"] == "RLOO":
        arm += "-rloo"
    if args.exclusion == "all-sampled":
        arm += "-all-sampled"
    if screen is not None:
        from residual_search import run_residual
        return run_residual(args, policy, screen, metadata, PROCESS_STARTED)
    run(args.work, args.output, arm, model=policy, limit=args.limit,
        batch_size=args.batch_size, model_metadata=metadata, invocation_started=PROCESS_STARTED)


if __name__ == "__main__":
    main()
