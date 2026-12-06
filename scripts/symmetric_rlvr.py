"""Direct QLoRA RLVR with symmetric group rewards, RLOO, and frozen-base KL."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl.equality_explorer import qlora_train as qwen
from rl.equality_explorer.qlora_oracle import TrainingOracle, training_records
from scripts import replicate


def escape_correctness(verdict, score):
    """Return bounded correctness credit only for explicit nonmembership in CanDis."""
    if not score["strict_accepted"]:
        return 0., "unverified"
    if score["novelty_eligible"]:
        # This is the native scope-3/SAT/Rewarder and canonical mismatch gate,
        # before the independent normalized input, teacher and repeat exclusions.
        return float(verdict["correctness_reward"]), "outside_candis"
    if verdict.get("canonical_equal") is True or verdict.get("command_rules"):
        return 0., "recognized_by_candis"
    return 0., "unknown_membership"


def share_group_credit(scores, correctness_policy="all-verified"):
    """Pool only normalized typed repeats and eligible novelty within one input."""
    typed = defaultdict(list)
    for draw in scores:
        if draw["verification"]["typed"]:
            score = draw["training_reward"]
            typed[score["normalized_candidate_sha256"]].append(score)
    for group in typed.values():
        repeat = math.fsum(item["repeat_reward"] for item in group) / len(group)
        eligible = [s for s in group if not s.get("unresolved_normalization") and
                    s["novelty_decision"] in ("first_normalized_nonteacher", "normalized_repeat")]
        novelty = math.fsum(s["novelty_reward"] for s in group)
        if novelty and not eligible:
            raise ValueError("Novelty credited without an eligible proof")
        for s in group:
            s["repeat_reward"] = repeat
            s["group_key_count"] = len(group)
            s["prior_group_occurrences"] = min(v["prior_occurrences"] for v in group)
            s["novelty_reward"] = 0.
        for s in eligible:
            s["novelty_reward"] = novelty / len(eligible)
            s["novelty_decision"] = "shared_new_key" if novelty else "previously_rewarded_key"
    for draw in scores:
        score = draw["training_reward"]
        if correctness_policy == "candis-escape":
            score["correctness_reward"], score["correctness_gate"] = escape_correctness(draw["verification"], score)
        elif correctness_policy != "all-verified":
            raise ValueError(f"Unknown correctness policy: {correctness_policy}")
        score["reward"] = math.fsum(score[k] for k in (
            "syntax_reward", "correctness_reward", "untyped_reward", "repeat_reward", "novelty_reward"))
        draw["reward"] = score["reward"]
    return scores


def score_group(oracle, row, texts, correctness_policy="all-verified"):
    # The original oracle owns all parsed/typed/SAT checks and the next-group
    # controller. Make its state transitions deterministic for a given multiset.
    order = sorted(range(len(texts)), key=texts.__getitem__)
    canonical_scores, controller = oracle.score_group(row, [texts[i] for i in order])
    restored = [None] * len(texts)
    for index, score in zip(order, share_group_credit(canonical_scores, correctness_policy), strict=True):
        restored[index] = score
    return restored, controller


def rloo(rewards):
    if len(rewards) < 2:
        raise ValueError("RLOO requires at least two completions per input")
    return [r - math.fsum(v for j, v in enumerate(rewards) if j != i) / (len(rewards)-1)
            for i, r in enumerate(rewards)]


def completion_logits(model, prompt, tokens):
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([prompt + tokens], dtype=torch.long, device=device)
    positions = torch.arange(len(prompt)-1, ids.shape[1]-1, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                     logits_to_keep=positions).logits[0]


def objective(logits, reference_logits, labels, advantage, beta, temperature):
    """Exact forward KL on the sampled states, over the entire vocabulary."""
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    lp = torch.log_softmax(logits.to(dtype) / temperature, dim=-1)
    lq = torch.log_softmax(reference_logits.detach().to(dtype) / temperature, dim=-1)
    selected = lp.gather(-1, labels.reshape(-1, 1)).sum()
    # The mass difference sums to zero. Keeping its derivative makes the
    # gradient *exactly* zero at equal distributions even in finite precision.
    p = lp.exp()
    kl = (p * (lp - lq) + (lq.exp() - p)).sum()
    return -advantage * selected + beta * kl, selected, kl


def replay(model, prompt, tokens, advantage, beta, temperature, group_size):
    with torch.no_grad(), model.disable_adapter():
        ref = completion_logits(model, prompt, tokens)
    logits = completion_logits(model, prompt, tokens)
    labels = torch.tensor(tokens, device=logits.device)
    loss, selected, kl = objective(logits, ref, labels, advantage, beta, temperature)
    (loss/group_size).backward()
    return [float(v.detach()) for v in (loss, selected, kl)]


def checkpoint(path, model, optimizer, counts, row, offset, repeat_scale, recipe):
    from peft import get_peft_model_state_dict
    temporary = path.with_suffix(".tmp")
    torch.save(dict(adapter=get_peft_model_state_dict(model), optimizer=optimizer.state_dict(),
                    counts=dict(counts), step=row, offset=offset, repeat_scale=repeat_scale,
                    recipe=recipe), temporary)
    temporary.replace(path)


def train(args):
    out = args.output.resolve()
    replicate.prepare(args.work)
    replicate.validate_model(args.base, False)
    receipt_sha = replicate.digest(replicate.RECEIPT)
    args.stage = "rl"
    args.revision = replicate.read(replicate.RECEIPT)["revision"]
    rows = training_records(args.work / "cohort", args.steps, seed=args.seed)
    schedule = [r["input_key"] for r in rows]
    if len(set(schedule)) != len(rows):
        raise ValueError("The sealed training schedule must visit each input exactly once")
    schedule_sha = sha256(json.dumps(schedule, separators=(",", ":")).encode()).hexdigest()
    settings = {k: (str(v) if isinstance(v, Path) else v) for k,v in vars(args).items()
                if k not in ("resume", "checkpoint_every")}
    recipe = dict(settings=settings, trainer_sha256=replicate.digest(Path(__file__)),
                  ordered_inputs_sha256=schedule_sha, base_receipt_sha256=receipt_sha)
    out.mkdir(parents=True, exist_ok=args.resume)
    ledger, saved = out / "training.jsonl", out / "checkpoint.pt"
    state = None
    if args.resume:
        state = torch.load(saved, map_location="cpu", weights_only=True)
        if state["recipe"] != recipe or not ledger.is_file() or ledger.stat().st_size < state["offset"]:
            raise ValueError("Recovery checkpoint and ledger do not match this run")
        if replicate.read(out / "report.json")["complete"]:
            raise ValueError("Training has already completed")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    started = time.monotonic()
    model, tokenizer, info = qwen.load_model(args, receipt_sha)
    if any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()):
        raise ValueError("On-policy replay requires dropout-free adapters and backbone")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                                  betas=(.9,.95), weight_decay=0.)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    counts = Counter()
    first = 0
    if state:
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(model, state.pop("adapter"))
        optimizer.load_state_dict(state.pop("optimizer"))
        counts.update(state["counts"])
        first = state["step"]
        with ledger.open("r+b") as stream:
            stream.truncate(state["offset"])
    report = dict(stage="rl", algorithm="RLOO", reference="untuned frozen NF4 base, adapter disabled",
                  kl="sum over generated positions of exact temperature-policy forward KL",
                  base_revision=args.revision, info=info, complete=False, **recipe)
    qwen.write_json(out/"report.json", report)
    with TrainingOracle(args.work/"cohort", replicate.CLASSES, replicate.RELEASE, replicate.NORMALIZER,
                        replicate.SEMANTIC) as oracle, ledger.open("a" if state else "x") as stream:
        if state:
            # All future input keys are fresh. Only the global adaptive scale
            # can carry reward information from completed groups.
            oracle.rewarder.repeat_scale = state["repeat_scale"]
        for i, row in enumerate(rows[first:], first+1):
            begin = time.monotonic()
            prompt = qwen.prompt_tokens(tokenizer, row)
            seed = qwen.stable_seed(args.seed, "qlora-rlvr", i, row["id"])
            texts, tokens, stopped, _ = qwen.sample(model, tokenizer, prompt, args, seed, record_probs=False)
            scores, controller = score_group(oracle, row, texts, args.correctness_policy)
            rewards = [s["reward"] for s in scores]
            advantages = rloo(rewards)
            model.train()
            replayed = [replay(model, prompt, t, a, args.kl_beta, args.temperature, len(tokens))
                        for t, a in zip(tokens, advantages, strict=True)]
            norm = qwen.adapter_update(model, optimizer)
            kl = math.fsum(r[2] for r in replayed)
            n_tokens = sum(map(len,tokens))
            new_keys = {s["training_reward"]["normalized_candidate_sha256"] for s in scores
                        if s["training_reward"]["novelty_reward"] > 0}
            counts.update(groups=1, updates=int(norm>0), draws=len(tokens), tokens=n_tokens,
                          typed=controller["typed_draws"], typed_repeats=controller["typed_repeats"],
                          verified=sum(s["training_reward"]["strict_accepted"] for s in scores),
                          discoveries=len(new_keys), nonconstant_reward_groups=int(len(set(rewards))>1))
            qwen.log_row(stream, dict(step=i, id=row["id"], input_key=row["input_key"], seed=seed,
                         token_ids=tokens, stopped=stopped, scores=scores, controller=controller,
                         rewards=rewards, advantages=advantages, replayed_logprob_sums=[v[1] for v in replayed],
                         loss=math.fsum(v[0] for v in replayed)/len(tokens), kl_sum=kl,
                         kl_per_token=kl/n_tokens, gradient_norm=norm, distinct_new_keys=len(new_keys),
                         seconds=time.monotonic()-begin))
            if i % args.checkpoint_every == 0 or i == len(rows):
                checkpoint(saved, model, optimizer, counts, i, stream.tell(), oracle.rewarder.repeat_scale, recipe)
            if i == 1 or i % 8 == 0 or i == len(rows):
                print(f"RLOO {i}/{len(rows)} {dict(counts)}", flush=True)
    model.save_pretrained(out/"adapter", safe_serialization=True)
    report.update(counts)
    report.update(complete=True, adapter_sha256=replicate.digest(out/"adapter/adapter_model.safetensors"),
                  adapter_config_sha256=replicate.digest(out/"adapter/adapter_config.json"),
                  ledger_sha256=replicate.digest(ledger), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  last_invocation_seconds=time.monotonic()-started)
    qwen.write_json(out/"report.json", report)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path, help="Directory for the sealed replication inputs")
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--steps", type=int, default=706)
    cli.add_argument("--rank", type=int, default=16)
    cli.add_argument("--lr", type=float, default=1e-6)
    cli.add_argument("--kl-beta", type=float, default=.02)
    cli.add_argument("--samples", type=int, default=8)
    cli.add_argument("--temperature", type=float, default=.8)
    cli.add_argument("--max-new-tokens", type=int, default=96)
    cli.add_argument("--max-length", type=int, default=2048)
    cli.add_argument("--seed", type=int, default=7493)
    cli.add_argument("--checkpoint-every", type=int, default=16)
    cli.add_argument("--correctness-policy", choices=("candis-escape", "all-verified"),
                     default="candis-escape", help="Gate correctness on an explicit CanDis mismatch (default), "
                     "or reproduce the earlier reward for every verified equivalence.")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.samples < 2 or min(args.rank,args.max_length,args.max_new_tokens,args.checkpoint_every,args.steps)<1:
        cli.error("Expected a group of at least two and positive training budgets")
    if any(not math.isfinite(v) or v<=0 for v in (args.lr, args.temperature, args.kl_beta)):
        cli.error("Expected positive finite learning rate, temperature and KL coefficient")
    train(args)


if __name__ == "__main__":
    main()
