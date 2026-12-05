"""Train a local token-span rewrite model with live, verifier-scored policy gradients."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import time

import torch

from . import vocab
from .data import alpha_key
from .model import Architecture, RewritePolicy
from .policy import (Edit, Prompt, draw, menu_logits, menu_options, mixed_precision,
                     sample_candidates, sample_menu, trajectory_scores)
from .proposals import proposal_candidates


@dataclass
class Record:
    row: dict
    prompt: Prompt
    teacher: Edit | None
    input_key: str


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(path, positions):
    groups = {}
    ids = set()
    train = []
    test = []
    census = Counter()
    inputs = {"train": set(), "test": set()}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            split, group, rid = row["split"], row["group"], row["id"]
            if rid in ids or groups.setdefault(group, split) != split or split not in {"train", "test"}:
                raise ValueError(f"Invalid split or duplicate id at record {rid}")
            ids.add(rid)
            census[f"{split}/total"] += 1
            prompt = Prompt.read(row["context"], row["source"])
            teacher = None
            if len(prompt.ids()) > positions:
                census[f"{split}/prompt_over_length"] += 1
                continue
            if split == "train":
                teacher = Edit.align(prompt.source, tuple(vocab.encode(row["target"])))
                if len(prompt.ids()) + len(teacher.replacement) - 1 > positions:
                    # The row can still be sampled for RL.
                    teacher = None
                    census["train/teacher_over_length"] += 1
            input_key = sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()
            if split == "test" and input_key in inputs[split]:
                census["test/duplicate_eligible_input"] += 1
                continue
            inputs[split].add(input_key)
            (train if split == "train" else test).append(Record(row, prompt, teacher, input_key))
            census[f"{split}/eligible/{row['origin']}"] += 1
    if inputs["train"] & inputs["test"]:
        raise ValueError("Cross-split alpha-normalized input duplication")
    for split in inputs:
        census[f"{split}/distinct_eligible_inputs"] = len(inputs[split])
    if not train or not test:
        raise ValueError("Both train and held-out eligible prompts required")
    return train, test, dict(census)


def balanced_order(records, rng):
    by_origin = defaultdict(list)
    for item in records:
        by_origin[item.row["origin"]].append(item)
    for rows in by_origin.values():
        rng.shuffle(rows)
    # Visit every available record once; alternate origins while both have records.
    groups = list(by_origin.values())
    return [group[index] for index in range(max(map(len, groups))) for group in groups if index < len(group)]


class Metrics:
    def __init__(self):
        self.counts = Counter()
        self.by_origin = defaultdict(Counter)
        self.statuses = Counter()
        self.passed = set()
        self.prompts = set()

    def add(self, record, results):
        rid = record.input_key
        self.prompts.add(rid)
        self.counts["prompts"] += 1
        count = self.by_origin[record.row["origin"]]
        count["prompts"] += 1
        if not results:
            self.counts["empty_neighborhood"] += 1
            count["empty_neighborhood"] += 1
        if any(r["accepted"] for r in results):
            self.passed.add(rid)
            self.counts["prompts_with_accepted"] += 1
            count["prompts_with_accepted"] += 1
        for result in results:
            self.statuses[result["status"]] += 1
            for target in (self.counts, count):
                target["samples"] += 1
                target["syntax_positive"] += int(result["syntax_reward"] > 0)
                target["accepted"] += int(result["accepted"])
                target["reward_sum"] += result["reward"]

    def report(self):
        return dict(counts=dict(self.counts), unique_prompts=len(self.prompts),
                    unique_prompts_with_accepted=len(self.passed), statuses=dict(self.statuses),
                    by_origin={k: dict(v) for k, v in self.by_origin.items()})


def score_group(verifier, stream, phase, step, mode, record, candidates):
    row = record.row
    results = []
    for candidate in candidates:
        result = verifier.score(row["context"], row["source"], candidate)
        # Fail closed if the verifier responds with an inconsistent scalar/label.
        s, c = result["syntax_reward"], result["correctness_reward"]
        if not (0 <= s <= 1 and 0 <= c <= 1 and math.isclose(result["reward"], s + c)
                and (not result["accepted"] or c > 0) and (not c or result["accepted"])):
            raise ValueError(f"Inconsistent verifier result for {row['id']}: {result}")
        results.append(result)
        stream.write(json.dumps(dict(phase=phase, step=step, mode=mode, id=row["id"],
                                     group=row["group"], origin=row["origin"], source=row["source"],
                                     candidate=candidate, verification=result), allow_nan=False) + "\n")
    stream.flush()
    return results


def loss_step(loss, optimizer, model, clip):
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return norm


def save_policy(model, path, provenance):
    # Preserve FP32 parameters so inference reloads the exact training weights.
    temporary = path.with_suffix(".tmp")
    torch.save({"architecture": asdict(model.config), "state_dict": model.state_dict(),
                "vocabulary": list(vocab.tokens()), "provenance": provenance, "format": "alloy-splice-policy-v1"}, temporary)
    os.replace(temporary, path)


def load_policy(checkpoint, device="cuda", expected_provenance=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["format"] != "alloy-splice-policy-v1" or saved["vocabulary"] != list(vocab.tokens()):
        raise ValueError("Incompatible model format or Alloy vocabulary")
    if expected_provenance and any(saved.get("provenance", {}).get(k) != v
                                   for k, v in expected_provenance.items()):
        raise ValueError("Checkpoint dataset, stage or seed disagrees with the requested warmstart")
    model = RewritePolicy(Architecture(**saved["architecture"]))
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


def supervised_loss(model, batch):
    with mixed_precision(model):
        bp, tp, n = trajectory_scores(model, [r.prompt for r in batch], [r.teacher for r in batch])
        pointer_loss, token_loss = -bp.mean(), -(tp / n).mean()
        return 0.5 * pointer_loss + token_loss, pointer_loss, token_loss


def warmstart(model, args, rows, rng, progress):
    eligible = [r for r in rows if r.teacher is not None]
    if not eligible:
        raise ValueError("No training teacher fits model context")
    device = next(model.parameters()).device
    opt = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, fused=device.type == "cuda",
                            betas=(0.9, 0.95), weight_decay=0.01)
    order = []
    used = set()
    origins = Counter()
    history = []
    start = time.monotonic()
    for step in range(1, args.sft_steps + 1):
        if len(order) < args.batch:
            order.extend(balanced_order(eligible, rng))
        batch, order = order[:args.batch], order[args.batch:]
        lr = args.sft_lr * min(step / max(1, min(12, args.sft_steps // 8)), 1.)
        for group in opt.param_groups:
            group["lr"] = lr
        loss, pointer_loss, token_loss = supervised_loss(model, batch)
        norm = loss_step(loss, opt, model, 1.)
        used.update(r.input_key for r in batch)
        origins.update(r.row["origin"] for r in batch)
        row = dict(step=step, loss=float(loss.detach()), pointer_loss=float(pointer_loss.detach()),
                   token_loss=float(token_loss.detach()), gradient_norm=norm)
        history.append(row)
        progress.write(json.dumps(dict(phase="warmstart", **row)) + "\n")
        progress.flush()
        if step == 1 or step % 20 == 0:
            print(f"Warmstart {step}/{args.sft_steps} loss={row['loss']:.4f}", flush=True)
    return dict(updates=len(history), examples=sum(origins.values()), distinct_inputs=len(used),
                by_origin=dict(origins), first=history[0], last=history[-1],
                seconds=time.monotonic()-start)


def stable_seed(seed, *parts):
    raw = ":".join(str(x) for x in (seed, *parts)).encode()
    return int.from_bytes(sha256(raw).digest()[:8], "little") % 2**63


@torch.no_grad()
def evaluate(model, args, records, verifier, stream, phase, uniform=False):
    modes = ["open", "menu"] + (["uniform_menu"] if uniform else [])
    reports = {mode: Metrics() for mode in modes}
    device = next(model.parameters()).device
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=cuda_devices):
        for step, record in enumerate(records, 1):
            row = record.row
            for mode in modes:
                seed = stable_seed(args.seed, "evaluation", row["id"], mode)
                torch.manual_seed(seed)
                if mode == "open":
                    edits = draw(model, record.prompt, args.samples, args.max_new_tokens, args.temperature)
                    candidates = [e.render(record.prompt.source) for e in edits]
                else:
                    menu = proposal_candidates(row["source"])
                    if mode == "uniform_menu":
                        options, _ = menu_options(model, record.prompt, menu)
                        candidates = random.Random(seed).choices(options, k=args.samples) if options else []
                    else:
                        candidates = sample_menu(model, row["context"], row["source"], menu,
                                                 args.samples, args.menu_temperature)
                results = score_group(verifier, stream, phase, step, mode, record, candidates)
                reports[mode].add(record, results)
            if step == 1 or step % 8 == 0:
                print(f"{phase} {step}/{len(records)}", flush=True)
    return {k: v.report() for k, v in reports.items()}


def reinforce(model, args, rows, rng, verifier, stream, progress):
    device = next(model.parameters()).device
    # No weight decay: when all verifier advantages vanish there must be no update.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rl_lr, fused=device.type == "cuda",
                                  betas=(0.9, 0.95), weight_decay=0)
    metrics = {mode: Metrics() for mode in ("open", "menu")}
    running = {mode: 0. for mode in metrics}
    nonzero = Counter()
    skipped = Counter()
    updated = 0
    gradients = []
    order = []
    open_quarters = [Metrics() for _ in range(4)]
    rehearsal_rng = random.Random(stable_seed(args.seed, "rehearsal"))
    rehearsal_pool = [r for r in rows if r.row["split"] == "train" and r.teacher is not None]
    if args.rehearsal_weight and not rehearsal_pool:
        raise ValueError("Supervised replay requires eligible training examples")
    rehearsal_order = []
    rehearsal_seen = set()
    rehearsal_origins = Counter()
    policy_signal_steps = 0
    start = time.monotonic()
    for step in range(1, args.rl_steps + 1):
        if not order:
            order = balanced_order(rows, rng)
        record = order.pop(0)
        row = record.row
        any_gradient = False
        for mode in metrics:
            with mixed_precision(model):
                if mode == "open":
                    edits = draw(model, record.prompt, args.samples, args.max_new_tokens, args.temperature)
                    candidates = [edit.render(record.prompt.source) for edit in edits]
                    bp, tp, _ = trajectory_scores(model, [record.prompt] * len(edits), edits, args.temperature)
                    lp = bp + tp
                else:
                    options, edits = menu_options(model, record.prompt, proposal_candidates(row["source"]))
                    if not edits:
                        metrics[mode].add(record, [])
                        continue
                    logits = menu_logits(model, record.prompt, edits) / args.menu_temperature
                    dist = torch.distributions.Categorical(logits=logits)
                    picks = dist.sample((args.samples,))
                    lp = dist.log_prob(picks)
                    candidates = [options[i] for i in picks.tolist()]
            results = score_group(verifier, stream, "rl", step, mode, record, candidates)
            metrics[mode].add(record, results)
            if mode == "open":
                open_quarters[4 * (step - 1) // args.rl_steps].add(record, results)
            if any(v["status"] in {"WORKER_ERROR", "TIMEOUT", "SOLVER_ERROR", "REWARDER_ERROR",
                                   "MODULE_ERROR", "INVALID_SOURCE", "CANONICAL_ERROR"} for v in results):
                skipped[mode] += 1
                continue
            rewards = torch.tensor([v["reward"] for v in results], device=device, dtype=torch.float32)
            # Both terms in the baseline are independent of action i. The previous
            # groups' average preserves a gradient when all current samples agree.
            leave_one_out = (rewards.sum() - rewards) / (len(rewards) - 1)
            advantage = rewards - (leave_one_out + running[mode]) / 2
            running[mode] = 0.9 * running[mode] + 0.1 * rewards.mean().item()
            if advantage.abs().max().item() > 1e-7:
                loss = -(lp * advantage).mean() / 2
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Nonfinite policy gradient loss")
                loss.backward()
                nonzero[mode] += 1
                any_gradient = True
            del lp
        policy_signal_steps += int(any_gradient)
        replay = {}
        if args.rehearsal_weight:
            while len(rehearsal_order) < args.rehearsal_batch:
                rehearsal_order.extend(balanced_order(rehearsal_pool, rehearsal_rng))
            batch, rehearsal_order = rehearsal_order[:args.rehearsal_batch], rehearsal_order[args.rehearsal_batch:]
            teacher_loss, _, _ = supervised_loss(model, batch)
            if not torch.isfinite(teacher_loss).item():
                raise FloatingPointError("Nonfinite supervised replay loss")
            (args.rehearsal_weight * teacher_loss).backward()
            rehearsal_seen.update(r.input_key for r in batch)
            rehearsal_origins.update(r.row["origin"] for r in batch)
            replay = dict(rehearsal_loss=float(teacher_loss.detach()),
                          rehearsal_ids=[r.row["id"] for r in batch])
            any_gradient = True
        norm = 0.
        if any_gradient:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            if norm > 0:
                optimizer.step()
                updated += 1
            optimizer.zero_grad(set_to_none=True)
        gradients.append(norm)
        progress.write(json.dumps(dict(phase="rl", step=step, id=row["id"], gradient_norm=norm,
                                       optimizer_updates=updated, reward_ema=running, **replay)) + "\n")
        progress.flush()
        if step == 1 or step % 5 == 0:
            print(f"RL {step}/{args.rl_steps} updates={updated} reward_ema={running}", flush=True)
    return dict(groups=args.rl_steps, optimizer_updates=updated, nonzero_advantage_groups=dict(nonzero),
                groups_with_policy_gradient_signal=policy_signal_steps,
                rehearsal=dict(weight=args.rehearsal_weight, batch=args.rehearsal_batch, by_origin=dict(rehearsal_origins),
                               distinct_inputs=len(rehearsal_seen), examples=sum(rehearsal_origins.values())),
                open_training_quarters=[m.report() for m in open_quarters],
                groups_skipped_infrastructure=dict(skipped), gradient_norm_max=max(gradients), modes={k: v.report() for k, v in metrics.items()},
                seconds=time.monotonic()-start)


def main():
    from .verifier import Verifier
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="JSONL with train and test records")
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path, help="CanDis source checkout")
    parser.add_argument("--output", required=True, type=Path, help="Fresh model artifact directory")
    parser.add_argument("--warmstart-checkpoint", type=Path, help="Resume from a completed SFT model checkpoint")
    parser.add_argument("--seed", type=int, default=7493)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--sft-steps", type=int, default=200)
    parser.add_argument("--rl-steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-prompts", type=int, default=24, help="0 evaluates every eligible test prompt")
    parser.add_argument("--samples", type=int, default=4, help="Rollouts per prompt, per mode")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--positions", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--menu-temperature", type=float, default=2.)
    parser.add_argument("--sft-lr", type=float, default=0.00015)
    parser.add_argument("--rl-lr", type=float, default=0.000008)
    parser.add_argument("--rehearsal-weight", type=float, default=0.,
                        help="Weight of training-only supervised loss during RL (0 disables replay)")
    parser.add_argument("--rehearsal-batch", type=int, default=4, help="Training teacher examples per RL group")
    parser.add_argument("--timeout", type=float, default=20.)
    args = parser.parse_args()
    if (min(args.sft_steps, args.rl_steps, args.batch, args.max_new_tokens, args.positions) < 1
            or args.samples < 2 or args.eval_prompts < 0 or args.rehearsal_batch < 1
            or not math.isfinite(args.rehearsal_weight) or args.rehearsal_weight < 0
            or min(args.temperature, args.menu_temperature, args.timeout, args.sft_lr, args.rl_lr) <= 0):
        parser.error("Positive training budgets, temperatures, rates, and at least two samples required")
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("This GPU run requires CUDA with BF16 compute")
    train, test, census = load_records(args.data, args.positions)
    evaluation = balanced_order(test, random.Random(stable_seed(args.seed, "heldout")))
    if args.eval_prompts:
        evaluation = evaluation[:args.eval_prompts]
    cfg = Architecture(len(vocab.tokens()), positions=args.positions)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    dataset_hash = file_hash(args.data)
    warm_provenance = {"stage": "warmstart", "dataset_sha256": dataset_hash, "seed": args.seed}
    if args.warmstart_checkpoint:
        model = load_policy(args.warmstart_checkpoint, args.device, expected_provenance=warm_provenance)
        if model.config != cfg:
            raise ValueError("Warmstart checkpoint architecture disagrees with this run")
    else:
        model = RewritePolicy(cfg).to(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = dict(format="alloy-equivalence-exploration-v1", architecture=asdict(cfg),
                  parameters=params, trainable_parameters=params, seed=args.seed, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
                  dataset_sha256=dataset_hash, dataset=census,
                  configuration={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  evaluation_ids=[r.row["id"] for r in evaluation],
                  code_sha256={p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    def report_now():
        tmp = args.output / "report.json.tmp"
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        os.replace(tmp, args.output / "report.json")
    report_now()
    print(f"{params:,} trainable parameters. {len(train)} train, {len(test)} held-out eligible.", flush=True)
    started = time.monotonic()
    with (args.output / "progress.jsonl").open("x") as progress:
        if args.warmstart_checkpoint:
            warm = args.warmstart_checkpoint
            report["warmstart"] = {"loaded_checkpoint": str(warm.resolve())}
        else:
            report["warmstart"] = warmstart(model, args, train, rng, progress)
            warm = args.output / "warmstart.pt"
            save_policy(model, warm, warm_provenance)
        report["warmstart_sha256"] = file_hash(warm)
        report_now()
        with Verifier(args.classes, args.source_root, timeout=args.timeout) as verifier:
            with (args.output / "rollouts.jsonl").open("x") as rollout:
                model.eval()
                report["before_rl"] = evaluate(model, args, evaluation, verifier, rollout, "before_rl", uniform=True)
                report_now()
                model.train()
                rl_seed = stable_seed(args.seed, "reinforce")
                torch.manual_seed(rl_seed)
                report["rl"] = reinforce(model, args, train, random.Random(rl_seed), verifier, rollout, progress)
                model.eval()
                ckpt = args.output / "policy.pt"
                save_policy(model, ckpt, dict(warm_provenance, stage="rl", warmstart_sha256=report["warmstart_sha256"]))
                report["checkpoint_sha256"] = file_hash(ckpt)
                report_now()
                report["after_rl"] = evaluate(model, args, evaluation, verifier, rollout, "after_rl")
    report.update(seconds=time.monotonic()-started, complete=True)
    if args.device == "cuda":
        report.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    report_now()
    print(f"Completed {args.output}", flush=True)


if __name__ == "__main__":
    main()
