"""Train a blind open policy on input IDs selected by a separate training-split search."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

from .open_novelty import (DATA_SHA, DIGEST, INFRA, PARENT_SHA, RECEIPT_SHA, checked_hash,
                           classify, line, reward_gradient, sampler, write_json)
from .policy import Prompt, draw
from .rewrite_normalizer import RewriteNormalizer
from .train import Record, file_hash, load_policy, save_policy, stable_seed
from .verifier import Verifier


NORMALIZER_SHA = "fef37c5e3e29015b6097af1f36ed58cad5c2002455aba3c85ac69e21dddf71dc"
TRAIN_CATALOG_SHA = "885a008dab8a76e3937624bb9fd0311b11eef7cbc9fb6c7f4838528d8acf9671"


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def allow_training_files(run, parent, output):
    """Keep witnesses, teacher text and test material outside this training process."""
    run = run.resolve()
    parent = parent.resolve()
    scope = run.parent
    trees = (run / "source", run / "normalizer/classes", output.resolve())
    allowed = {parent / n for n in ("model/report.json", "model/policy.pt", "verifier-build-receipt.json")}
    allowed.update(run / n for n in ("selection/selected.jsonl", "selection/report.json", "normalizer/build.json",
                                     "blind/selected-report.json", "blind/selected-inputs.jsonl", "blind/selected-reward-exclusions.jsonl"))
    opened = set()

    def audit(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if not path.is_relative_to(scope):
            return
        if path not in allowed and not any(path.is_relative_to(tree) for tree in trees):
            raise PermissionError(f"Blind training cannot open {path}")
        opened.add(str(path))

    sys.addaudithook(audit)
    return opened


def selected_prompts(run):
    blind = run / "blind"
    summary = read(blind / "selected-report.json")
    if (not summary["complete"] or summary["dataset_sha256"] != DATA_SHA
            or summary["original_catalog_sha256"] != TRAIN_CATALOG_SHA
            or summary["normalizer_build_sha256"] != NORMALIZER_SHA):
        raise ValueError("Unexpected blind input projection")
    checked_hash(blind / "selected-inputs.jsonl", summary["inputs_sha256"])
    checked_hash(blind / "selected-reward-exclusions.jsonl", summary["exclusions_sha256"])
    selection = run / "selection"
    receipt = read(selection / "report.json")
    if receipt["complete"] is not True or receipt.get("cross_input_witness_exclusion") is not True:
        raise ValueError("Incomplete blind input selection")
    checked_hash(selection / "selected.jsonl", receipt["selected_sha256"])
    if summary["selected_sha256"] != receipt["selected_sha256"] or summary["selection_report_sha256"] != file_hash(selection/"report.json"):
        raise ValueError("Blind projection belongs to a different mining cohort")
    selected = {}
    for row in rows(selection / "selected.jsonl"):
        if set(row) != {"id", "input_key"} or row["id"] in selected:
            raise ValueError("Selection must contain unique IDs and input keys only")
        selected[row["id"]] = row["input_key"]
    if not selected or len(set(selected.values())) != len(selected):
        raise ValueError("Empty selection or repeated input key")
    records = []
    for row in rows(blind / "selected-inputs.jsonl"):
        if set(row) != {"id", "input_key", "context", "source", "group", "origin"}:
            raise ValueError("Blind prompts must contain only source and provenance")
        if row["id"] not in selected:
            raise ValueError("Unselected input in source-only projection")
        if row["input_key"] != selected[row["id"]]:
            raise ValueError("Selected input identity mismatch")
        prompt = Prompt.read(row["context"], row["source"])
        if len(prompt.ids()) > 512:
            raise ValueError("Selected input outside the context window")
        records.append(Record(row, prompt, None, row["input_key"]))
    if {r.row["id"] for r in records} != set(selected) or len(records) != len(selected):
        raise ValueError("Missing or repeated selected input")
    return records, summary, receipt


class BlindRewarder:
    target_repeat_rate = 0.5
    scale_step = 0.25
    min_repeat_scale = 0.5
    max_repeat_scale = 2.0
    max_repeat_multiplier = 2.0

    def __init__(self, run, selected, normalizer, repeat_penalty=None, untyped_penalty=0.0, *, adaptive_repeats=False):
        if repeat_penalty is not None and (not math.isfinite(repeat_penalty) or repeat_penalty < 0):
            raise ValueError("Repeat penalty must be finite and nonnegative")
        if not math.isfinite(untyped_penalty) or untyped_penalty < 0:
            raise ValueError("Untyped penalty must be finite and nonnegative")
        if adaptive_repeats and (repeat_penalty is None or not math.isfinite(self.max_repeat_multiplier * repeat_penalty)):
            raise ValueError("Adaptive repeats require a finite base and capped repeat cost")
        self.known = {}
        self.normalizer = normalizer
        self.discoveries = set()
        self.track_repeats = repeat_penalty is not None or untyped_penalty > 0
        self.repeat_penalty = repeat_penalty or 0.0
        self.untyped_penalty = untyped_penalty
        self.adaptive_repeats = adaptive_repeats
        self.repeat_scale = 1.0
        self.group_typed_draws = 0
        self.group_typed_repeats = 0
        self.occurrences = Counter()
        for row in rows(run / "blind/selected-reward-exclusions.jsonl"):
            if set(row) != {"input_key", "source_ast_sha256", "normalized_source_sha256", "normalized_teacher_sha256"}:
                raise ValueError("Exclusions must contain digests only")
            key = row["input_key"]
            if key not in selected:
                continue
            values = [key, row["source_ast_sha256"], row["normalized_source_sha256"], *row["normalized_teacher_sha256"]]
            if key in self.known or not row["normalized_teacher_sha256"] or not all(DIGEST.fullmatch(v) for v in values):
                raise ValueError("Invalid teacher exclusion set")
            self.known[key] = (row["source_ast_sha256"], row["normalized_source_sha256"], set(row["normalized_teacher_sha256"]))
        if self.known.keys() != selected:
            raise ValueError("Missing teacher exclusions")

    def finish_group(self):
        """Update the scale for the next input using only well-typed draws."""
        if not self.adaptive_repeats:
            return {}
        previous_scale = self.repeat_scale
        if self.group_typed_draws:
            rate = self.group_typed_repeats / self.group_typed_draws
            adjusted = previous_scale + self.scale_step * (rate - self.target_repeat_rate)
            self.repeat_scale = min(self.max_repeat_scale, max(self.min_repeat_scale, adjusted))
        metrics = dict(repeat_scale=previous_scale, next_repeat_scale=self.repeat_scale,
                       typed_draws=self.group_typed_draws, typed_repeats=self.group_typed_repeats)
        self.group_typed_draws = self.group_typed_repeats = 0
        return metrics

    def score(self, record, candidate, verdict, amount):
        score = classify(verdict, 0.)
        score["novelty_decision"] = "outside_candis_check_failed"
        raw_src, src, teachers = self.known[record.input_key]
        if score["novelty_eligible"] or (self.track_repeats and verdict["typed"]):
            normalized = self.normalizer.normalize(record.row["context"], candidate)
            dst = normalized["normalized_sha256"]
            if (raw_src != verdict["source_ast_sha256"] or normalized["ast_sha256"] != verdict["candidate_ast_sha256"]
                    or not DIGEST.fullmatch(dst)):
                raise ValueError("Normalizer and strict verifier ASTs disagree")
            score.update(normalized_source_sha256=src, normalized_candidate_sha256=dst)
        if self.track_repeats:
            if verdict["typed"]:
                kind, key = "normalized_ast", score["normalized_candidate_sha256"]
            else:
                # Exact rendered text measures repetition in the audit only.
                kind, key = "rendered_text", sha256(candidate.encode("utf-8")).hexdigest()
            identity = record.input_key, kind, key
            prior = self.occurrences[identity]
            self.occurrences[identity] += 1
            repeat_reward = -self.repeat_penalty if verdict["typed"] and prior else 0.0
            if self.adaptive_repeats:
                if verdict["typed"]:
                    self.group_typed_draws += 1
                    if prior:
                        self.group_typed_repeats += 1
                        # The first duplicate costs one scaled unit. Later duplicates
                        # approach twice that unit, with an overall cap in base units.
                        multiplier = min(self.max_repeat_multiplier, self.repeat_scale * (2.0 - 1.0 / prior))
                        repeat_reward = -self.repeat_penalty * multiplier
                score["repeat_scale"] = self.repeat_scale
            untyped_reward = 0.0 if verdict["typed"] else -self.untyped_penalty
            score.update(repeat_key_kind=kind, repeat_key_sha256=key, prior_occurrences=prior,
                         repeat_reward=repeat_reward, untyped_reward=untyped_reward)
            score["reward"] += repeat_reward + untyped_reward
        if not score["novelty_eligible"]:
            return score
        pair = record.input_key, dst
        if src == dst:
            reason = "normalized_input"
        elif dst in teachers:
            reason = "normalized_teacher"
        elif pair in self.discoveries:
            reason = "normalized_repeat"
        else:
            reason = "first_normalized_nonteacher"
            self.discoveries.add(pair)
            score["reward"] += amount
            score["novelty_reward"] = amount
        score["novelty_decision"] = reason
        return score


def train(args):
    run, parent = args.run.resolve(), args.parent.resolve()
    parent_sha = getattr(args, "parent_sha256", PARENT_SHA)
    if not DIGEST.fullmatch(parent_sha):
        raise ValueError("Expected a lowercase SHA-256 for the shared parent checkpoint")
    arm = getattr(args, "arm_name", None) or ("bonus" if args.bonus else "control")
    repeat_penalty = getattr(args, "repeat_penalty", None)
    untyped_penalty = getattr(args, "untyped_penalty", 0.0)
    adaptive_repeats = getattr(args, "adaptive_repeats", False)
    return_to_go = adaptive_repeats or getattr(args, "return_to_go", False)
    output = run / arm / "model"
    opened = allow_training_files(run, parent, output)
    if os.getenv("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("Deterministic training requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 required")
    base = Path(__file__).parent
    normalizer_dir = run / "normalizer"
    checked_hash(normalizer_dir / "build.json", NORMALIZER_SHA)
    parent_report = read(parent / "model/report.json")
    checked_hash(parent / "model/policy.pt", parent_sha)
    checked_hash(parent / "verifier-build-receipt.json", RECEIPT_SHA)
    if not parent_report["complete"] or parent_report["dataset_sha256"] != DATA_SHA or parent_report["checkpoint_sha256"] != parent_sha:
        raise ValueError("Pinned parent differs")
    for name in ("train.py", "policy.py", "data.py", "vocab.py", "model.py", "verifier.py"):
        checked_hash(base / name, parent_report["code_sha256"][name])
    for name, expected in read(parent / "verifier-build-receipt.json")["sha256"].items():
        path = Path(name)
        if path.suffix == ".class":
            checked_hash(args.classes / "explorer" / path.name, expected)
        elif path.suffix == ".jar":
            checked_hash(args.source_root / "lib" / path.name, expected)
        elif path.name in {"FormulaShape.java", "EqualityVerifier.java", "verifier.py"}:
            checked_hash(base / path.name, expected)
    records, projection, selected = selected_prompts(run)
    selection_keys = {r.input_key for r in records}
    schedule = sampler(records, random.Random(stable_seed(7493, "train-mined", "inputs")))
    model = load_policy(parent / "model/policy.pt", "cuda", {"stage": "rl", "dataset_sha256": DATA_SHA,
                        "seed": parent_report["seed"], "warmstart_sha256": parent_report["warmstart_sha256"]})
    if asdict(model.config) != parent_report["architecture"] or sum(t.numel() for t in model.parameters()) != 257405953:
        raise ValueError("Unexpected parent architecture")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-6, fused=True, betas=(0.9, 0.95), weight_decay=0.)
    counts = Counter()
    statuses = Counter()
    touched = set()
    schedule_hash = sha256()
    baseline = 0.
    config = dict(groups=400,samples=8,seed=7493,lr=2e-6,temperature=1.0,max_new_tokens=32,
                  novelty_bonus=args.bonus,deterministic=True,device="cuda",classes=str(args.classes.resolve()),
                  source_root=str(args.source_root.resolve()),rehearsal_weight=0,rehearsal_batch=0)
    cost_metadata = {}
    if repeat_penalty is not None or untyped_penalty:
        cost_metadata = dict(repeat_penalty=repeat_penalty or 0.0, untyped_penalty=untyped_penalty,
                             repeat_policy="per-input-typed-normalized-ast-and-flat-untyped")
    if adaptive_repeats:
        cost_metadata.update(repeat_policy="adaptive-typed-repeat-v1", repeat_scale_initial=1.0,
                             repeat_rate_target=BlindRewarder.target_repeat_rate, repeat_scale_step=BlindRewarder.scale_step,
                             repeat_scale_min=BlindRewarder.min_repeat_scale, repeat_scale_max=BlindRewarder.max_repeat_scale,
                             repeat_multiplier_max=BlindRewarder.max_repeat_multiplier)
    if return_to_go:
        cost_metadata["policy_credit"] = "group-return-to-go"
    config.update(cost_metadata)
    report = dict(complete=False, format="blind-mined-open-v1", checkpoint_stage="open_novelty", architecture=asdict(model.config),
                  parameters=257405953, seed=7493, dataset_sha256=DATA_SHA, parent_checkpoint_sha256=parent_sha,
                  parent_report_sha256=file_hash(parent / "model/report.json"), verifier_receipt_sha256=RECEIPT_SHA,
                  normalizer_build_sha256=NORMALIZER_SHA, selected_sha256=selected["selected_sha256"], selection_inputs=len(records),
                  training_source_projection_sha256=projection["inputs_sha256"], exclusion_registry_sha256=projection["exclusions_sha256"],
                  novelty_policy="first-normalized-nonteacher-per-input", deterministic_algorithms=True, configuration=config,
                  cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"], torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), code_sha256={p.name:file_hash(p) for p in base.glob("*.py")})
    output.mkdir(parents=True,exist_ok=False)
    write_json(output / "report.json", report)
    start = time.monotonic()
    with RewriteNormalizer(normalizer_dir, args.source_root) as normalizer, Verifier(args.classes, args.source_root, 20.) as verifier, \
         (output/"rollouts.jsonl").open("x") as rollouts, (output/"progress.jsonl").open("x") as progress:
        rewarder = BlindRewarder(run, selection_keys, normalizer, repeat_penalty, untyped_penalty,
                                 adaptive_repeats=adaptive_repeats)
        for step in range(1,401):
            record = next(schedule)
            row = record.row
            touched.add(record.input_key)
            seed = stable_seed(7493,"train-mined","open",step,row["id"])
            torch.manual_seed(seed)
            edits = draw(model,record.prompt,8,32,1.)
            rewards = []
            for sample, edit in enumerate(edits,1):
                candidate = edit.render(record.prompt.source)
                verdict = verifier.score(row["context"], row["source"], candidate)
                if verdict["status"] in INFRA:
                    raise RuntimeError(f"Verifier infrastructure failure at {step}/{sample}: {verdict}")
                score = rewarder.score(record,candidate,verdict,args.bonus)
                statuses[verdict["status"]] += 1
                counts["draws"] += 1
                counts["syntax_positive"] += int(score["syntax_reward"]>0)
                counts["bounded_accepted"] += int(score["strict_accepted"])
                counts["novelty_eligible"] += int(score["novelty_eligible"])
                counts["bonus_awarded"] += int(score["novelty_reward"]>0)
                counts[score["novelty_decision"]] += 1
                if rewarder.track_repeats:
                    repeat = score["prior_occurrences"] > 0
                    counts["repeat_draws"] += int(repeat)
                    counts["typed_repeat_draws"] += int(verdict["typed"] and repeat)
                    counts["untyped_draws"] += int(not verdict["typed"])
                    counts["penalized_draws"] += int(score["repeat_reward"] < 0 or score["untyped_reward"] < 0)
                    counts["repeat_reward_total"] += score["repeat_reward"]
                    counts["untyped_reward_total"] += score["untyped_reward"]
                rewards.append(score["reward"])
                line(rollouts,dict(phase="rl",mode="open",split="train",stratum="mined",id=row["id"],input_key=record.input_key,
                                   group=row["group"],origin=row["origin"],source=row["source"],seed=seed,step=step,sample=sample,
                                   edit=asdict(edit),candidate=candidate,verification=verdict,training_reward=score))
            optimizer.zero_grad(set_to_none=True)
            group_metrics = rewarder.finish_group()
            policy_loss, signal = reward_gradient(model,record.prompt,edits,rewards,baseline,1.,4,return_to_go=return_to_go)
            baseline = 0.9 * baseline + 0.1 * sum(rewards)/len(rewards)
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)) if signal else 0.
            if norm>0:
                optimizer.step()
                counts["optimizer_updates"] += 1
            counts["groups_with_policy_advantage"] += int(signal)
            schedule_hash.update((json.dumps([step,row["id"],seed])+"\n").encode())
            line(progress,dict(step=step,id=row["id"],input_key=record.input_key,seed=seed,stratum="mined",
                               gradient_norm=norm,policy_loss=policy_loss,policy_signal=signal,mean_reward=sum(rewards)/len(rewards),
                               **group_metrics))
            progress.flush()
            rollouts.flush()
            if step==1 or step%50==0:
                print(f"Blind RL {step}/400, eligible={counts['novelty_eligible']}, distinct={len(rewarder.discoveries)}",flush=True)
    ckpt=output/"policy.pt"
    save_policy(model.eval(),ckpt,dict(stage="open_novelty",dataset_sha256=DATA_SHA,parent_checkpoint_sha256=parent_sha,
                seed=7493,novelty_bonus=args.bonus,novelty_policy=report["novelty_policy"],selected_sha256=selected["selected_sha256"],
                **cost_metadata))
    report.update(complete=True,checkpoint_sha256=file_hash(ckpt),train_counts=dict(counts),statuses=dict(statuses),
                  input_keys_trained=len(touched),unique_non_teacher_discoveries=len(rewarder.discoveries),
                  matched_schedule_sha256=schedule_hash.hexdigest(),seconds=time.monotonic()-start,
                  sampled_rollouts=3200,supervised_examples=0,external_edit_actions=0,cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                  artifacts={s:file_hash(output/s) for s in ("rollouts.jsonl","progress.jsonl")},
                  acquisition_paths_opened=sorted(opened),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(output/"report.json",report)
    print("Finished", output, dict(counts),flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--parent",type=Path,required=True)
    cli.add_argument("--parent-sha256", default=PARENT_SHA,
                     help="Expected checkpoint digest of the shared parent for a replication. Defaults to the original parent.")
    cli.add_argument("--source-root",type=Path,required=True)
    cli.add_argument("--classes",type=Path,required=True)
    cli.add_argument("--bonus",type=float,choices=(0.,2.),required=True)
    cli.add_argument("--repeat-penalty", type=float, default=1.0,
                     help="Base cost of a repeated well-typed rewrite for the same input (default: 1).")
    cli.add_argument("--adaptive-repeats", action="store_true",
                     help="Scale the typed repeat cost by recurrence and the recent typed repeat rate; use group return-to-go.")
    cli.add_argument("--return-to-go", action="store_true",
                     help="Use group return-to-go with a fixed penalty for a matched control. Automatic with --adaptive-repeats.")
    cli.add_argument("--untyped-penalty", type=float, default=1.0,
                     help="Subtract this fixed amount from every malformed or unresolved output (default: 1).")
    cli.add_argument("--arm-name", choices=("bonus", "control", "baseline"), help="Output directory for independent reward ablations.")
    train(cli.parse_args())
