#!/usr/bin/env python3
"""Audit when frontier feedback actually reached the live model in a paired BM25 comparison."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from replicate import RECEIPT, ROOT, SEED, digest, read
from rl.equality_explorer.train import stable_seed


def sealed_schedule():
    raw = gzip.decompress((ROOT / "replication/inputs/schedules/heldout.jsonl.gz").read_bytes())
    expected = read(ROOT / "replication/inputs.json")["schedules/heldout.jsonl"]["sha256"]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Held-out schedule differs from its receipt")
    return [json.loads(line) for line in raw.splitlines()]


def load_run(folder, condition, arm=None):
    protocol = read(folder / "protocol.json")
    summary = read(folder / "summary.json")
    ledger = folder / "draws.jsonl.gz"
    if (not summary["complete"] or summary["draws_sha256"] != digest(ledger)
            or summary["protocol_sha256"] != digest(folder / "protocol.json")
            or summary["inputs"] != protocol["cohort"] or summary["budget"] != 32 or protocol["budget"] != 32):
        raise ValueError("Incomplete or mismatched live-generation ledger")
    metadata = protocol["model_metadata"]
    if metadata["condition"] != condition or protocol["arm"] != (arm or "bm25-" + condition):
        raise ValueError("Unexpected conditioning policy")
    prior, models, per_input = {}, {}, {}
    origins = {r["input_key"]: r["origin"] for r in sealed_schedule()}
    counts = Counter()
    strata = defaultdict(Counter)
    conditioned_lineages = defaultdict(set)
    with gzip.open(ledger, "rt") as stream:
        for draw in map(json.loads, stream):
            key, slot = draw["input_key"], draw["ordinal"]
            history = prior.setdefault(key, {})
            if slot != per_input.get(key, 0) + 1:
                raise ValueError("Out-of-order draw")
            per_input[key] = slot
            if draw["stage"] == "model":
                gen = draw["generation"]
                parent = gen["conditioning_parent_key"]
                if gen["known_pivots"] != len(history) or gen["seed"] != stable_seed(
                        SEED, "frontier-bm25-v1", key, gen["model_ordinal"]):
                    raise ValueError("Model history or random stream mismatch")
                if parent is not None:
                    if (condition != "frontier" or parent not in history or
                            (gen["conditioning_parent_slot"], gen["conditioning_parent_depth"]) != history[parent]
                            or draw["parent_key"] != parent):
                        raise ValueError("Invalid model-visible pivot")
                elif draw["parent_slot"] != 0:
                    raise ValueError("Original-only prompt was assigned a descendant parent")
                if gen["prompt_tokens"] > gen["padded_width"] or gen["gpu_s"] <= 0 or not gen["token_ids"]:
                    raise ValueError("Incomplete live model provenance")
                models[(key, slot)] = (draw, tuple(history))
                for tally in (counts, strata[origins[key]]):
                    tally["model_draws"] += 1
                    tally["draws_with_available_pivot"] += bool(history)
                    tally["conditioned_draws"] += parent is not None
                    tally["conditioned_discoveries"] += draw["discovery"] and parent is not None
                    tally["model_discoveries"] += draw["discovery"]
                    tally["model_discoveries_outside_root"] += draw["discovery"] and draw["outside_root_menu"]
            if draw["discovery"]:
                normalized = draw["normalized_candidate"]
                if normalized is None or normalized in history:
                    raise ValueError("Repeated discovery")
                history[normalized] = (slot, draw["parent_depth"] + 1)
                direct = draw["stage"] == "model" and draw["generation"]["conditioning_parent_key"] is not None
                inherited = draw["parent_slot"] in conditioned_lineages[key]
                if direct or inherited:
                    conditioned_lineages[key].add(slot)
                for tally in (counts, strata[origins[key]]):
                    tally["discoveries_with_conditioned_model_ancestry"] += direct or inherited
                    tally["mutation_discoveries_with_conditioned_model_ancestry"] += draw["stage"] != "model" and inherited
    if len(prior) != summary["inputs"] or set(per_input.values()) != {32} or len(models) != 8 * len(prior):
        raise ValueError("Incomplete 32-slot cohort")
    with_feedback = {key for (key, _), (d, _) in models.items() if d["generation"]["conditioning_parent_key"] is not None}
    model_hits = {key for (key, _), (d, _) in models.items() if d["discovery"]}
    model_off_menu = {key for (key, _), (d, _) in models.items() if d["discovery"] and d["outside_root_menu"]}
    first_hits = {key: min((slot for slot, _ in h.values()), default=None) for key, h in prior.items()}
    for key, slot in first_hits.items():
        for tally in (counts, strata[origins[key]]):
            tally["inputs"] += 1
            tally["inputs_with_any_discovery"] += slot is not None
            tally["inputs_with_model_discovery"] += key in model_hits
            tally["inputs_with_model_discovery_outside_root"] += key in model_off_menu
            tally["inputs_receiving_feedback"] += key in with_feedback
    return metadata, models, {**counts, "origin": dict(strata)}, first_hits


def replay_prompts(folder, tokenizer_dir):
    """Reconstruct every model-visible prompt and exact-token exclusion set from earlier ledger rows."""
    from transformers import AutoTokenizer
    from frontier_model import FrontierPolicy, load_index
    from rl.equality_explorer.hybrid_neural import prompt_digest
    for entry in read(RECEIPT)["files"]:
        if entry["path"] in {"chat_template.jinja", "tokenizer.json", "tokenizer_config.json"}:
            if digest(tokenizer_dir / entry["path"]) != entry["sha256"]:
                raise ValueError("Tokenizer differs from the pinned snapshot")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    records = {row["input_key"]: row for row in sealed_schedule()}
    protocol = read(folder / "protocol.json")
    condition = protocol["model_metadata"]["condition"]
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=tokenizer.eos_token_id))
    policy = FrontierPolicy(model, tokenizer, load_index(records.values()), condition == "frontier")
    history = defaultdict(list)
    model_rows = 0
    with gzip.open(folder / "draws.jsonl.gz", "rt") as f:
        for draw in map(json.loads, f):
            key, slot = draw["input_key"], draw["ordinal"]
            prior = history[key]
            if draw["stage"] == "model":
                gen = draw["generation"]
                chosen = prior[-1] if prior else {}
                ids, demos, _, pivot = policy.prompt(records[key], prior, chosen, slot)
                actual = (prompt_digest(ids), len(ids), demos, pivot["key"] if pivot else None, len(prior))
                expected = (gen["prompt_sha256"], gen["prompt_tokens"], gen["bm25_example_ids"],
                            gen["conditioning_parent_key"], gen["known_pivots"])
                if actual != expected:
                    raise ValueError(f"Live prompt replay differs at {key} slot {slot}")
                tokens = gen["token_ids"]
                body = tuple(tokens[:-1] if gen["stopped"] else tokens)
                prior_mask, mask_receipt = policy.exclusion(key, prior, with_receipt=True)
                if any(gen[k] != value for k, value in mask_receipt.items()):
                    raise ValueError(f"Blocked alias provenance differs at {key} slot {slot}")
                if prior_mask.contains(body):
                    raise ValueError("Live model generated a blocked token sequence")
                text = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
                if text != draw["candidate"]:
                    raise ValueError("Archived tokens decode to a different predicate")
                model_rows += 1
            policy.observe(draw)
            if draw["discovery"]:
                prior.append(dict(key=draw["normalized_candidate"], candidate=draw["candidate"], slot=slot,
                                  depth=draw["parent_depth"] + 1, stage=draw["stage"]))
    if model_rows != 8 * protocol["cohort"]:
        raise ValueError("Incomplete prompt audit")
    return model_rows


def audit(open_path, frontier_path):
    protocols = [read(folder / "protocol.json") for folder in (open_path, frontier_path)]
    shared_protocol = ("cohort", "budget", "batch_size", "acgn", "schedule_sha256", "menu_sha256",
                       "references_sha256", "verifier_sha256", "normalizer_sha256", "source_sha256",
                       "seed", "model_slots", "selection", "promotion")
    if any(protocols[0][key] != protocols[1][key] for key in shared_protocol):
        raise ValueError("The paired search engine, slot schedule or verifier differs")
    old, original, old_counts, open_hits = load_run(open_path, "open")
    new, closed, new_counts, closed_hits = load_run(frontier_path, "frontier")
    shared = ("base_revision", "adapter_sha256", "bank_sha256", "decoder_sha256", "policy_sha256",
              "temperature", "context", "horizon", "pivot_reserve", "packages", "cuda_runtime",
              "retrieval_sha256", "prompt_builder_sha256", "model_loader_sha256")
    if original.keys() != closed.keys() or any(old[k] != new[k] for k in shared):
        raise ValueError("The comparison is mismatched")
    paired = Counter(pre_feedback_mismatches=0)
    paired["inputs_with_different_first_hit_slot"] = sum(slot != closed_hits[k] for k, slot in open_hits.items())
    paired["inputs_hit_only_by_open"] = sum(slot is not None and closed_hits[k] is None for k, slot in open_hits.items())
    paired["inputs_hit_only_by_frontier"] = sum(slot is None and closed_hits[k] is not None for k, slot in open_hits.items())
    ever_conditioned = set()
    for key, slot in sorted(original):
        left, left_history = original[(key, slot)]
        right, right_history = closed[(key, slot)]
        lg, rg = left["generation"], right["generation"]
        for field in ("seed", "bm25_example_ids", "padded_width", "batch_size", "decoder_batch"):
            if lg[field] != rg[field]:
                raise ValueError(f"Paired {field} differs for {key} at {slot}")
        changed = lg["prompt_sha256"] != rg["prompt_sha256"]
        active = rg["conditioning_parent_key"] is not None
        if changed != active:
            raise ValueError("Context changed without a verified pivot, or failed to change with a pivot")
        if active:
            ever_conditioned.add(key)
        if key not in ever_conditioned:
            paired["pre_feedback_model_draws"] += 1
            if (left_history != right_history or lg["token_ids"] != rg["token_ids"]):
                paired["pre_feedback_mismatches"] += 1
        paired["changed_prompts"] += changed
        paired["changed_candidates_on_changed_prompts"] += changed and left["candidate"] != right["candidate"]
        paired["changed_candidates_on_all_prompts"] += left["candidate"] != right["candidate"]
    return dict(open=dict(old_counts), frontier=dict(new_counts), paired=dict(paired),
                adapter_sha256=old["adapter_sha256"], bank_sha256=old["bank_sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--open", type=Path, help="Open half of a matched original-adapter pair")
    mode.add_argument("--integrated", type=Path, help="Completed RLOO frontier arm")
    cli.add_argument("--frontier", type=Path, help="Frontier half of the matched pair")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--tokenizer", type=Path, help="Pinned local snapshot for full prompt and exclusion replay")
    args = cli.parse_args()
    if args.integrated:
        if args.frontier:
            cli.error("--frontier pairs with --open")
        arm = "bm25-frontier-rloo"
        metadata, _, counts, _ = load_run(args.integrated, "frontier", arm=arm)
        result = dict(arm=arm, adapter_sha256=metadata["adapter_sha256"], frontier=counts)
        runs = [(arm, args.integrated)]
    else:
        if not args.frontier:
            cli.error("--open requires --frontier")
        result = audit(args.open, args.frontier)
        runs = [("open", args.open), ("frontier", args.frontier)]
    if args.tokenizer:
        result["replayed_prompts_and_exclusions"] = {name: replay_prompts(folder, args.tokenizer)
                                                      for name, folder in runs}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True))
