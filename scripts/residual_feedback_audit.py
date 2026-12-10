#!/usr/bin/env python3
"""Rebuild each residual prompt and exact completion mask from strictly earlier per-input evidence."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

from replicate import SEED, digest, read
from frontier_feedback_audit import replay_tokenizer, sealed_schedule
from frontier_meter import FIELDS
from frontier_model import FrontierPolicy, HORIZON, load_index
from residual_search import GPU_DRAWS, load_screen, schedule_slots
from rl.equality_explorer.exclusion_decode import validated_body
from rl.equality_explorer.exclusion_mutation import write_json
from rl.equality_explorer.hybrid_neural import prompt_digest
from rl.equality_explorer.train import stable_seed


def check(screen, folder, tokenizer, stops, *, index=None, registration=None):
    proto, summary = read(folder / "protocol.json"), read(folder / "summary.json")
    metadata = proto["model_metadata"]
    seed = proto["seed"]
    if seed != SEED:
        from full_menu_multiseed import registered_seed
        expected = registered_seed(seed) if registration is None else registration
        if proto["allocation_seed"] != SEED or proto["registered_protocol_sha256"] != expected:
            raise ValueError("Wrong allocation seed or experimental registration")
    if not (
        summary["complete"]
        and summary["complete_dataset"]
        and summary["model_draws"] == GPU_DRAWS
        and proto["cpu_draws_sha256"] == screen.summary["draws_sha256"]
        and digest(folder / "protocol.json") == summary["protocol_sha256"]
        and digest(folder / "draws.jsonl.gz") == summary["draws_sha256"]
        and digest(folder / "allocation.json") == proto["allocation_sha256"]
    ):
        raise ValueError("Incomplete, mismatched, or modified residual arm")
    if read(folder / "allocation.json") != [
        dict(id=r["id"], input_key=r["input_key"], draws=screen.budgets[r["input_key"]])
        for r in screen.residual
    ]:
        raise ValueError("Saved allocations differ from CPU-only selection")
    if screen.full_root:
        if (any(proto.get(k) != v for k, v in screen.full_root["protocol"].items())
                or summary.get("full_root_screen") != screen.full_root["cost"]):
            raise ValueError("Wrong complete-menu handoff or stage cost")
    if metadata["eos_ids"] != sorted(stops):
        raise ValueError("Stopping token IDs differ from the pinned model and tokenizer")
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=list(stops)))
    prompts = FrontierPolicy(
        model, tokenizer, load_index(sealed_schedule()) if index is None else index, metadata["condition"] == "frontier"
    )

    @lru_cache(maxsize=32768)
    def encoded(text):
        return tuple(tokenizer.encode(text, add_special_tokens=False))

    records = {r["input_key"]: r for r in screen.residual}
    plans = {k: schedule_slots(min(screen.budgets.values()), n, paired_rounds=5 if screen.full_root else None)
             for k, n in screen.budgets.items()}
    sampled = defaultdict(dict)
    spellings = defaultdict(dict)
    found, next_slot, totals = defaultdict(list), Counter(), Counter()

    def observe(raw):
        norm = raw["normalized_candidate"]
        if norm is not None:
            key = raw["input_key"]
            spellings[key, norm].setdefault(raw["candidate"], raw["ordinal"])
        if raw["discovery"]:
            found[key].append(
                dict(
                    key=norm,
                    candidate=raw["candidate"],
                    slot=raw["ordinal"],
                    stage=raw["stage"],
                    depth=1 + raw["parent_depth"],
                )
            )

    for records_for_one in screen.prefix.values():
        for row in records_for_one:
            observe(row)
    # Sample-token records in each spelling can differ from its canonical tokenizer encoding.
    spelling_paths = defaultdict(dict)
    batches = {}
    cost = Counter()
    charged_gpu = 0.0
    with gzip.open(folder / "draws.jsonl.gz", "rt") as stream:
        for draw in map(json.loads, stream):
            key, slot, local = draw["input_key"], draw["ordinal"], draw["residual_slot"]
            next_slot[key] += 1
            if (
                local != next_slot[key]
                or local + len(screen.prefix[key]) != slot
                or plans[key][local - 1] != draw["model_ordinal"]
                or (draw["model_ordinal"] is not None) != (draw["stage"] == "model")
                or draw["id"] != records[key]["id"]
            ):
                raise ValueError("Invalid residual slot, origin, or schedule")
            if draw["stage"] == "model":
                gen = draw["generation"]
                history = found[key]
                ids, demos, width, parent = prompts.prompt(
                    records[key], history, history[-1] if history else {}, slot
                )
                if (
                    gen["prompt_sha256"] != prompt_digest(ids)
                    or gen["prompt_tokens"] != len(ids)
                    or gen["bm25_example_ids"] != demos
                    or gen["known_pivots"] != len(history)
                    or gen["conditioning_parent_key"] != (parent["key"] if parent else None)
                    or gen["conditioning_parent_slot"] != (parent["slot"] if parent else 0)
                    or gen["conditioning_parent_depth"] != (parent["depth"] if parent else 0)
                    or gen["model_ordinal"] != draw["model_ordinal"]
                    or gen["seed"] != draw["seed"]
                    or gen["seed"] != stable_seed(seed, "frontier-bm25-v1", key, draw["model_ordinal"])
                ):
                    raise ValueError(f"Prompt, seed or frontier parent differs at {key} #{slot}")
                sequence = tuple(
                    validated_body({**gen, "candidate": draw["candidate"]}, tokenizer, stops, HORIZON)
                )
                paths, maskable, sources = set(), set(), []
                for prior in history:
                    norm = prior["key"]
                    for spelling, first in sorted(spellings[key, norm].items(), key=lambda item: item[1]):
                        aliases = spelling_paths[key, spelling]
                        eligible = [path for path in (encoded(spelling), *aliases) if len(path) <= HORIZON]
                        if eligible:
                            maskable.add(norm)
                        paths.update(eligible)
                        sources.append([norm, first, sorted(aliases.values())])
                if gen["mask_sources"] != sources or gen["masked_keys"] != len(maskable):
                    raise ValueError("Verified spelling provenance differs")
                if metadata["exclusion"] == "all-sampled":
                    extra = sampled[key].keys() - paths
                    if gen["sampled_source_slots"] != sorted(sampled[key].values()) or gen[
                        "extra_sampled_paths"
                    ] != len(extra):
                        raise ValueError("Earlier neural token provenance differs")
                    paths.update(sampled[key])
                    totals["draws_with_extra_sampled_masks"] += bool(extra)
                if (
                    gen["blocked_token_sequences"] != len(paths)
                    or gen["blocked_tokens_sha256"] != prompt_digest(sorted(paths))
                    or sequence in paths
                ):
                    raise ValueError(f"Live completion violated its token mask at {key} #{slot}")
                totals.update(
                    neural_draws=1,
                    repeated_bodies=int(sequence in sampled[key]),
                    conditioned=int(bool(parent)),
                )
                sampled[key].setdefault(sequence, slot)
                if draw["normalized_candidate"] is not None:
                    spelling_paths[key, draw["candidate"]].setdefault(sequence, slot)
                batch_id = gen["decoder_batch"]
                if batch_id not in batches:
                    if batch_id != len(batches) + 1:
                        raise ValueError("Device batches are out of order")
                    charged_gpu += gen["batch_gpu_s"]
                batch = batches.setdefault(batch_id, [])
                batch.append(
                    (key, width, gen["padded_width"], gen["batch_size"], gen["batch_gpu_s"], draw["gpu_s"])
                )
            if draw["stage"] != "model" and (draw["gpu_s"] != 0
                    or draw["seed"] != stable_seed(seed, "frontier-distinct-v1", key, slot)):
                raise ValueError("Symbolic seed or device charge differs")
            if min(draw[k] for k in FIELDS) < 0 or min(draw["wall_s"], draw["gpu_s"]) < 0:
                raise ValueError("Negative elapsed resource charge")
            cost.update({k: draw[k] for k in (*FIELDS, "wall_s", "gpu_s")})
            if (
                draw["cumulative_sat_calls"] != cost["sat_calls"]
                or not math.isclose(draw["cumulative_gpu_s"], charged_gpu, abs_tol=1e-7)
                or not math.isclose(
                    draw["inclusive_cumulative_gpu_s"], charged_gpu + summary["startup_gpu_s"], abs_tol=1e-7
                )
                or not math.isclose(
                    draw["inclusive_cumulative_wall_s"],
                    draw["cumulative_wall_s"] + summary["inclusive_startup_wall_s"],
                    abs_tol=1e-7,
                )
            ):
                raise ValueError("Chronological resource totals differ")
            observe(draw)
    gpu = 0.0
    for number in range(1, len(batches) + 1):
        entries = batches[number]
        width = max(entry[1] for entry in entries)
        amount = entries[0][4]
        if not (
            len({e[0] for e in entries}) == len(entries) <= proto["batch_size"]
            and all(e[2] == width and e[3] == len(entries) and e[4] == amount for e in entries)
            and amount > 0
            and math.isclose(sum(e[5] for e in entries), amount)
        ):
            raise ValueError("CUDA batch, padding width or batch shares differ")
        gpu += amount
    if (
        set(next_slot) != set(plans)
        or any(len(p) != next_slot[k] for k, p in plans.items())
        or totals["neural_draws"] != GPU_DRAWS
        or not math.isclose(gpu, summary["gpu_s"])
        or any(cost[k] != summary[k] for k in FIELDS)
        or not math.isclose(cost["gpu_s"], gpu, abs_tol=1e-7)
        or not math.isclose(cost["wall_s"], summary["actual_elapsed_wall_s"], abs_tol=1e-7)
        or (metadata["exclusion"] == "all-sampled" and totals["repeated_bodies"])
    ):
        raise ValueError("Incomplete decoding replay or incorrect CUDA accounting")
    return dict(
        complete=True,
        arm=proto["arm"],
        cpu_draws_sha256=proto["cpu_draws_sha256"],
        draws_sha256=summary["draws_sha256"],
        **totals,
        decoded_batches=len(batches),
        decode_gpu_s=gpu,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--full-root", type=Path, help="Supplemental complete-menu census to include")
    parser.add_argument("--arm", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tokenizer, stops = replay_tokenizer(args.tokenizer)
    screen = load_screen(args.screen, sealed_schedule())
    if args.full_root:
        from full_menu_screen import continue_screen
        screen = continue_screen(screen, args.full_root)
    result = check(screen, args.arm, tokenizer, stops)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
