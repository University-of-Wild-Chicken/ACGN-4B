"""Continue the pinned local model with open-policy RL and a CanDis disagreement bonus."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import threading
import time

import torch

from . import vocab
from .data import alpha_key
from .policy import Edit, Prompt, draw, mixed_precision, trajectory_scores
from .train import Record, balanced_order, file_hash, load_policy, save_policy, stable_seed, supervised_loss
from .verifier import Verifier


PARENT_SHA = "a1a75f7d0d3caf76596bd48ac6a51a471d0459b0175fc73124f3d9e560920a6d"
DATA_SHA = "110bd2044eb592165fe67b586e5ca8e089b3cafb4a93870e117d11533b64d2f9"
RECEIPT_SHA = "b1794d599eeb30bb8042031cb3adc418c35346c660905466ee19523bc04e8d4f"
INFRA = {"WORKER_ERROR", "TIMEOUT", "CANONICAL_ERROR", "MODULE_ERROR", "SOLVER_ERROR",
         "REWARDER_ERROR", "INVALID_SOURCE"}
DIGEST = re.compile(r"[a-f0-9]{64}")


def different_digests(left, right):
    return (isinstance(left, str) and DIGEST.fullmatch(left) is not None and
            isinstance(right, str) and DIGEST.fullmatch(right) is not None and left != right)


def classify(verdict, bonus):
    """Use exact verifier evidence. A missing canonical or rule decision earns no bonus."""
    syntax = verdict["syntax_reward"]
    accepted = verdict["accepted"] is True
    correct = verdict["correctness_reward"]
    if (type(verdict["accepted"]) is not bool or syntax not in (0., 0.1)
            or correct != float(accepted) or not math.isclose(verdict["reward"], syntax + correct)):
        raise ValueError(f"Inconsistent raw reward: {verdict}")
    base_verified = (accepted and syntax == 0.1 and verdict["status"] == "BOUNDED_EQUIVALENT"
                     and verdict.get("typed") is True and verdict.get("positive_sat") is True
                     and verdict.get("negative_sat") is True and verdict.get("counterexample") is False
                     and verdict.get("rewarder_score") == 1.0 and verdict.get("solver") == "sat4j"
                     and all(verdict.get(k) == 3 for k in ("scope", "bitwidth", "maxseq"))
                     and different_digests(verdict.get("source_ast_sha256"), verdict.get("candidate_ast_sha256")))
    if accepted and not base_verified:
        raise ValueError(f"Accepted verdict lacks bounded proof evidence: {verdict}")
    mismatch = verdict.get("canonical_equal") is False
    distinct_keys = different_digests(verdict.get("source_canonical"), verdict.get("candidate_canonical"))
    rules = verdict.get("command_rules")
    no_rule = isinstance(rules, list) and len(rules) == 0
    eligible = base_verified and mismatch and distinct_keys and no_rule
    novelty = float(bonus) if eligible else 0.
    return dict(strict_accepted=base_verified, canonical_explicitly_false=mismatch,
                different_canonical_digests=distinct_keys, command_rules_explicitly_empty=no_rule,
                novelty_eligible=eligible, syntax_reward=syntax, correctness_reward=correct,
                novelty_reward=novelty, reward=syntax+correct+novelty)


class DistinctNovelty:
    """Keep the first off-CanDis, nonteacher AST for each input in training draw order."""

    def __init__(self, teachers):
        self.teachers = teachers
        self.discoveries = set()

    def score(self, input_key, verdict, bonus):
        score = classify(verdict, 0.)
        reason = "outside_candis_check_failed"
        if score["novelty_eligible"]:
            key = (input_key, verdict["candidate_ast_sha256"])
            if key in self.teachers:
                reason = "known_teacher"
            elif key in self.discoveries:
                reason = "repeat"
            else:
                reason = "first_non_teacher"
                self.discoveries.add(key)
                score["novelty_reward"] = float(bonus)
                score["reward"] += float(bonus)
        score["novelty_decision"] = reason
        return score


class NormalizedNovelty:
    """Compare normalized input, all its teacher answers, and earlier normalized discoveries."""

    def __init__(self, teachers, normalizer):
        self.normalizer = normalizer
        self.teachers = defaultdict(list)
        for (input_key, digest), expression in teachers.items():
            self.teachers[input_key].append((digest, expression))
        self.discoveries = set()

    def key(self, context, expression, expected_ast):
        result = self.normalizer.normalize(context, expression)
        raw, normalized = result["ast_sha256"], result["normalized_sha256"]
        if raw != expected_ast or not isinstance(normalized, str) or not DIGEST.fullmatch(normalized):
            raise ValueError("Normalizer identity differs from the strict verifier or lacks a key")
        return normalized

    def score(self, record, candidate, verdict, bonus):
        score = classify(verdict, 0.)
        score["novelty_decision"] = "outside_candis_check_failed"
        if not score["novelty_eligible"]:
            return score
        context = record.row["context"]
        src = self.key(context, record.row["source"], verdict["source_ast_sha256"])
        dst = self.key(context, candidate, verdict["candidate_ast_sha256"])
        teachers = sorted({self.key(context, expression, raw)
                           for raw, expression in self.teachers[record.input_key]})
        if not teachers:
            raise ValueError("Missing normalized teacher set for training input")
        found = (record.input_key, dst)
        if src == dst:
            reason = "normalized_input"
        elif dst in teachers:
            reason = "normalized_teacher"
        elif found in self.discoveries:
            reason = "normalized_repeat"
        else:
            reason = "first_normalized_nonteacher"
            self.discoveries.add(found)
            score["novelty_reward"] = float(bonus)
            score["reward"] += float(bonus)
        score.update(novelty_decision=reason, normalized_source_sha256=src,
                     normalized_candidate_sha256=dst, normalized_teacher_sha256=teachers)
        return score


def checked_hash(path, expected):
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch at {path}: expected {expected}, observed {actual}")
    return actual


def verify_runtime(args):
    checked_hash(args.data, DATA_SHA)
    checked_hash(args.verifier_receipt, RECEIPT_SHA)
    receipt = json.loads(args.verifier_receipt.read_text())
    # Receipt was created on the original host; resolve executable artifacts by
    # their logical role so the same pinned build can be moved with the run.
    for name, expected in receipt["sha256"].items():
        p = Path(name)
        if p.suffix == ".class":
            active = args.classes / "explorer" / p.name
        elif p.suffix == ".jar":
            active = args.source_root / "lib" / p.name
        elif p.name in ("EqualityVerifier.java", "FormulaShape.java", "verifier.py"):
            active = Path(__file__).with_name(p.name)
        else:
            continue
        checked_hash(active, expected)


def train_rows(path):
    rows = []
    ids = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] == "test":
                continue
            if row["split"] != "train" or row["id"] in ids:
                raise ValueError("Unexpected split or duplicate training row")
            ids.add(row["id"])
            prompt = Prompt.read(row["context"], row["source"])
            teacher = Edit.align(prompt.source, tuple(vocab.encode(row["target"])))
            if len(prompt.ids()) + len(teacher.replacement) - 1 > 512:
                raise ValueError(f"Pinned training example exceeds context: {row['id']}")
            key = sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()
            rows.append(Record(row, prompt, teacher, key))
    if len(rows) != 3708:
        raise ValueError("Unexpected pinned training split")
    return rows


def write_json(path, record):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def line(stream, payload):
    stream.write(json.dumps(payload, allow_nan=False) + "\n")


def scan(args):
    verify_runtime(args)
    rows = train_rows(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "teacher-scan.jsonl"
    workers = []
    local = threading.local()
    statuses = Counter()
    off_by_origin = Counter()

    def score(record):
        if not hasattr(local, "worker"):
            local.worker = Verifier(args.classes, args.source_root, args.timeout)
            workers.append(local.worker)
        r = record.row
        verdict = local.worker.score(r["context"], r["source"], r["target"])
        return dict(id=r["id"], split=r["split"], input_key=record.input_key, origin=r["origin"],
                    group=r["group"], source=r["source"], teacher=r["target"],
                    verification=verdict, eligibility=classify(verdict, 0.))

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, output.open("x") as stream:
            for i, result in enumerate(pool.map(score, rows), 1):
                line(stream, result)
                statuses[result["verification"]["status"]] += 1
                if result["eligibility"]["novelty_eligible"]:
                    off_by_origin[result["origin"]] += 1
                if i % 500 == 0:
                    stream.flush()
                    print(f"Teacher scan {i}/{len(rows)} eligible={sum(off_by_origin.values())}", flush=True)
    finally:
        for worker in workers:
            worker.close()
    report = dict(complete=True, rows=len(rows), data_sha256=DATA_SHA, verifier_receipt_sha256=RECEIPT_SHA,
                  file_sha256=file_hash(output), statuses=dict(statuses),
                  off_candis_teacher_rows=sum(off_by_origin.values()), off_candis_by_origin=dict(off_by_origin))
    write_json(args.output / "scan-report.json", report)
    print(json.dumps(report), flush=True)


def checked_scan(folder, records):
    report = json.loads((folder / "scan-report.json").read_text())
    if (report.get("complete") is not True or report["data_sha256"] != DATA_SHA
            or report["verifier_receipt_sha256"] != RECEIPT_SHA or report["rows"] != len(records)):
        raise ValueError("Teacher scan used different inputs")
    scan_path = folder / "teacher-scan.jsonl"
    checked_hash(scan_path, report["file_sha256"])
    rows = {r.row["id"]: r for r in records}
    accepted, off = [], []
    teacher_asts = {}
    seen = set()
    with scan_path.open() as stream:
        for payload in map(json.loads, stream):
            rid = payload["id"]
            record = rows[rid]
            if (rid in seen or payload["split"] != "train" or payload["input_key"] != record.input_key
                    or payload["source"] != record.row["source"] or payload["teacher"] != record.row["target"]):
                raise ValueError(f"Teacher scan identity mismatch at {rid}")
            seen.add(rid)
            score = classify(payload["verification"], 0.)
            if score != payload["eligibility"]:
                raise ValueError(f"Teacher scan classification changed at {rid}")
            teacher_ast = payload["verification"].get("candidate_ast_sha256")
            if not isinstance(teacher_ast, str) or not DIGEST.fullmatch(teacher_ast):
                raise ValueError(f"Missing resolved teacher answer at {rid}")
            teacher_asts[(record.input_key, teacher_ast)] = record.row["target"]
            if score["strict_accepted"]:
                accepted.append(record)
            if score["novelty_eligible"]:
                off.append(record)
    if seen != set(rows) or not off or len(off) != report["off_candis_teacher_rows"]:
        raise ValueError("Incomplete teacher scan or no verified positive teachers for stratification")
    return accepted, off, report, teacher_asts


def unique_prompts(records):
    unique = {}
    for record in records:
        unique.setdefault(record.input_key, record)
    return list(unique.values())


def sampler(records, rng):
    while True:
        yield from balanced_order(records, rng)


def reward_gradient(model, prompt, edits, rewards, baseline, temperature, microbatch, *, return_to_go=False):
    device = next(model.parameters()).device
    if return_to_go:
        # A draw affects later novelty bonuses and repeat costs for this input.
        # The pre-group EMA is independent of every current draw.
        suffixes = []
        remaining = 0.
        for reward in reversed(rewards):
            remaining += reward - baseline
            suffixes.append(remaining)
        advantages = torch.tensor(suffixes[::-1], device=device)
    else:
        data = torch.tensor(rewards, device=device)
        leave_one_out = (data.sum() - data) / (len(data) - 1)
        advantages = data - (leave_one_out + baseline) / 2.
    if advantages.abs().max().item() < 1e-7:
        return 0., False
    # Compute the exact sampled joint span/emission log probabilities, preserving
    # capped trajectories without appending a counterfactual EOS action.
    total = 0.
    for i in range(0, len(edits), microbatch):
        chunk = edits[i:i+microbatch]
        with mixed_precision(model):
            bp, tp, _ = trajectory_scores(model, [prompt] * len(chunk), chunk, temperature)
            loss = -((bp + tp) * advantages[i:i+len(chunk)]).sum() / len(edits)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Nonfinite open policy loss")
        loss.backward()
        total += loss.detach().item()
    return total, True


def train(args):
    if args.deterministic:
        if args.device == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("Deterministic CUDA training requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    verify_runtime(args)
    checked_hash(args.checkpoint, PARENT_SHA)
    parent = json.loads(args.parent_report.read_text())
    if (parent.get("complete") is not True or parent["checkpoint_sha256"] != PARENT_SHA
            or parent["dataset_sha256"] != DATA_SHA or parent["parameters"] != 257405953):
        raise ValueError("Expected completed strict parent training report")
    for name in ("policy.py", "model.py", "train.py", "vocab.py", "data.py", "verifier.py"):
        checked_hash(Path(__file__).with_name(name), parent["code_sha256"][name])
    rows = train_rows(args.data)
    accepted_teachers, off_teachers, scan_report, teacher_asts = checked_scan(args.scan, rows)
    history = DistinctNovelty(teacher_asts) if args.distinct_non_teacher else None
    normalizer = nullcontext()
    if args.normalization is not None:
        from .rewrite_normalizer import RewriteNormalizer
        normalizer = RewriteNormalizer(args.normalization, args.source_root)
        history = NormalizedNovelty(teacher_asts, normalizer)
    if args.device == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("This run requires CUDA BF16")
    model = load_policy(args.checkpoint, args.device, {
        "stage": "rl", "dataset_sha256": DATA_SHA, "seed": parent["seed"],
        "warmstart_sha256": parent["warmstart_sha256"]})
    if asdict(model.config) != parent["architecture"]:
        raise ValueError("Parent architecture mismatch")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=device.type == "cuda",
                                  betas=(0.9, 0.95), weight_decay=0.)
    model.train()
    all_prompts, enriched = unique_prompts(rows), unique_prompts(off_teachers)
    def stream(pool, name):
        return sampler(pool, random.Random(stable_seed(args.seed, "open-novelty", name)))
    broad = stream(all_prompts, "policy-broad")
    narrow = stream(enriched, "policy-positive")
    broad_replay = stream(accepted_teachers, "replay-broad")
    narrow_replay = stream(off_teachers, "replay-positive")
    args.output.mkdir(parents=True, exist_ok=False)
    base = Path(__file__).parent
    report = dict(complete=False, format="open-novelty-v1", checkpoint_stage="open_novelty",
                  architecture=asdict(model.config), parameters=parent["parameters"],
                  seed=args.seed, dataset_sha256=DATA_SHA, parent_checkpoint_sha256=PARENT_SHA,
                  parent_report_sha256=file_hash(args.parent_report), verifier_receipt_sha256=RECEIPT_SHA,
                  teacher_scan_sha256=scan_report["file_sha256"], training_rows=len(rows),
                  broad_prompts=len(all_prompts), positive_teacher_prompts=len(enriched),
                  broad_rehearsal_teachers=len(accepted_teachers), positive_teachers=len(off_teachers),
                  configuration={k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  code_sha256={name: file_hash(base / name) for name in
                               ("open_novelty.py", "train.py", "policy.py", "model.py", "vocab.py", "verifier.py", "data.py")},
                  device=torch.cuda.get_device_name() if device.type == "cuda" else "CPU",
                  torch=str(torch.__version__))
    if history is not None:
        report["known_teacher_ast_pairs"] = len(teacher_asts)
        report["novelty_policy"] = "first-nonteacher-per-input-ast"
    if args.normalization is not None:
        report["novelty_policy"] = "first-normalized-nonteacher-per-input"
        report["code_sha256"]["rewrite_normalizer.py"] = file_hash(base / "rewrite_normalizer.py")
        report["normalizer_build_sha256"] = file_hash(args.normalization / "build.json")
    if args.deterministic:
        report["deterministic_algorithms"] = torch.are_deterministic_algorithms_enabled()
        report["cublas_workspace_config"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    write_json(args.output / "report.json", report)
    counts = Counter()
    statuses = Counter()
    by_origin = {"alloy4fun": Counter(), "synthetic": Counter()}
    positive_prompts, positive_pairs = set(), set()
    schedule = sha256()
    baseline = 0.
    started = time.monotonic()
    print(f"Open-only continuation: {len(all_prompts)} broad and {len(enriched)} positive-teacher prompts. "
          f"Bonus {args.novelty_bonus}; {args.groups} x {args.samples} open draws.", flush=True)
    with normalizer, Verifier(args.classes, args.source_root, args.timeout) as verifier, (
            args.output / "rollouts.jsonl").open("x") as rollouts, (
            args.output / "progress.jsonl").open("x") as progress:
        for step in range(1, args.groups + 1):
            stratum = "broad" if step % 2 else "positive_teacher"
            record = next(broad if step % 2 else narrow)
            row = record.row
            seed = stable_seed(args.seed, "open-novelty", "sample", step, row["id"])
            torch.manual_seed(seed)
            edits = draw(model, record.prompt, args.samples, args.max_new_tokens, args.temperature)
            rewards = []
            infrastructure = False
            hits = 0
            for ordinal, edit in enumerate(edits, 1):
                candidate = edit.render(record.prompt.source)
                verdict = verifier.score(row["context"], row["source"], candidate)
                if args.normalization is not None:
                    score = history.score(record, candidate, verdict, args.novelty_bonus)
                elif history is None:
                    score = classify(verdict, args.novelty_bonus)
                else:
                    score = history.score(record.input_key, verdict, args.novelty_bonus)
                statuses[verdict["status"]] += 1
                infrastructure |= verdict["status"] in INFRA
                hits += int(score["novelty_eligible"])
                if score["novelty_eligible"]:
                    positive_prompts.add(record.input_key)
                    positive_pairs.add((record.input_key, verdict["candidate_ast_sha256"]))
                for target in (counts, by_origin[row["origin"]]):
                    target["draws"] += 1
                    target["syntax_positive"] += int(score["syntax_reward"] > 0)
                    target["bounded_accepted"] += int(score["strict_accepted"])
                    target["novelty_eligible"] += int(score["novelty_eligible"])
                    target["bonus_awarded"] += int(score["novelty_reward"] > 0)
                    if history is not None:
                        target[score["novelty_decision"]] += 1
                rewards.append(score["reward"])
                line(rollouts, dict(phase="rl", mode="open", split="train", step=step, sample=ordinal,
                     id=row["id"], input_key=record.input_key, group=row["group"], origin=row["origin"],
                     stratum=stratum, seed=seed, source=row["source"], candidate=candidate,
                     edit=asdict(edit), verification=verdict, training_reward=score))
            rollouts.flush()
            optimizer.zero_grad(set_to_none=True)
            policy_loss, signal = 0., False
            if not infrastructure:
                policy_loss, signal = reward_gradient(model, record.prompt, edits, rewards, baseline,
                                                       args.temperature, args.microbatch)
                baseline = 0.9 * baseline + 0.1 * sum(rewards) / len(rewards)
            # Rehearsal always uses pre-scanned training teacher targets and never
            # supplies actions to the open sampler or substitutes for policy draws.
            batch = [next(narrow_replay if i % 2 else broad_replay) for i in range(args.rehearsal_batch)]
            replay_loss, _, _ = supervised_loss(model, batch)
            if not torch.isfinite(replay_loss).item():
                raise FloatingPointError("Nonfinite supervised rehearsal loss")
            (args.rehearsal_weight * replay_loss).backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
            if norm > 0:
                optimizer.step()
                counts["optimizer_updates"] += 1
            counts["groups_skipped_rl_infrastructure"] += int(infrastructure)
            counts["groups_with_policy_advantage"] += int(signal)
            counts["groups_with_novelty_eligible"] += int(hits > 0)
            counts["rehearsal_examples"] += len(batch)
            replay_ids = [r.row["id"] for r in batch]
            schedule.update((json.dumps([step, row["id"], seed, replay_ids])+"\n").encode())
            line(progress, dict(step=step, id=row["id"], input_key=record.input_key, stratum=stratum,
                                gradient_norm=norm, policy_loss=policy_loss, policy_signal=signal,
                                infrastructure=infrastructure, mean_reward=sum(rewards) / len(rewards),
                                novelty_hits=hits, rehearsal_loss=replay_loss.detach().item(),
                                rehearsal_train_ids=replay_ids))
            progress.flush()
            if step == 1 or step % 25 == 0:
                print(f"Open RL {step}/{args.groups} eligible={counts['novelty_eligible']} "
                      f"unique eligible pairs={len(positive_pairs)}", flush=True)
    ckpt = args.output / "policy.pt"
    metadata = dict(stage="open_novelty", dataset_sha256=DATA_SHA, parent_checkpoint_sha256=PARENT_SHA,
                    seed=args.seed, novelty_bonus=args.novelty_bonus)
    if history is not None:
        metadata["novelty_policy"] = report["novelty_policy"]
        metadata["teacher_scan_sha256"] = report["teacher_scan_sha256"]
        report["unique_non_teacher_discoveries"] = len(history.discoveries)
    save_policy(model.eval(), ckpt, metadata)
    report.update(complete=True, checkpoint_sha256=file_hash(ckpt), train_counts=dict(counts),
                  statuses=dict(statuses), by_origin={k: dict(v) for k,v in by_origin.items()},
                  unique_eligible_prompts=len(positive_prompts), unique_eligible_ast_pairs=len(positive_pairs),
                  matched_schedule_sha256=schedule.hexdigest(), seconds=time.monotonic()-started,
                  artifacts={p: file_hash(args.output / p) for p in ("progress.jsonl", "rollouts.jsonl")})
    if device.type == "cuda":
        report.update(peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
    write_json(args.output / "report.json", report)
    print(f"Completed {args.output}: {counts['novelty_eligible']} novelty-eligible open draws.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("scan", help="Verify existing training teachers, before either policy arm")
    tr = sub.add_parser("train", help="Continue the pinned full-scale checkpoint using open proposals")
    for q in (sp, tr):
        q.add_argument("--data", type=Path, required=True)
        q.add_argument("--verifier-receipt", type=Path, required=True)
        q.add_argument("--classes", type=Path, required=True)
        q.add_argument("--source-root", type=Path, required=True)
        q.add_argument("--output", type=Path, required=True, help="New output directory")
        q.add_argument("--timeout", type=float, default=20.)
    sp.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    tr.add_argument("--checkpoint", type=Path, required=True)
    tr.add_argument("--parent-report", type=Path, required=True)
    tr.add_argument("--scan", type=Path, required=True, help="Directory completed by scan")
    tr.add_argument("--novelty-bonus", type=float, choices=(0., 2.), required=True)
    mode = tr.add_mutually_exclusive_group()
    mode.add_argument("--normalization", type=Path,
                      help="Frozen normalized rewrite service for comparing the input, teachers and past discoveries")
    tr.add_argument("--deterministic", action="store_true", help="Use deterministic training kernels")
    mode.add_argument("--distinct-non-teacher", action="store_true",
                    help="Award the bonus once per input and candidate AST, excluding all training teacher answers for that input")
    tr.add_argument("--groups", type=int, default=400)
    tr.add_argument("--samples", type=int, default=8)
    tr.add_argument("--microbatch", type=int, default=4)
    tr.add_argument("--max-new-tokens", type=int, default=32)
    tr.add_argument("--temperature", type=float, default=1.)
    tr.add_argument("--lr", type=float, default=2e-6)
    tr.add_argument("--rehearsal-weight", type=float, default=1.)
    tr.add_argument("--rehearsal-batch", type=int, default=4)
    tr.add_argument("--seed", type=int, default=7493)
    tr.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        p.error("Positive finite verifier timeout required")
    if args.command == "scan":
        scan(args)
    else:
        if (min(args.groups, args.microbatch, args.rehearsal_batch, args.max_new_tokens) < 1 or args.samples < 2 or
                not all(math.isfinite(x) and x > 0 for x in (args.lr, args.temperature, args.rehearsal_weight))):
            p.error("Positive finite optimizer budgets and at least two open samples are required")
        train(args)


if __name__ == "__main__":
    main()
