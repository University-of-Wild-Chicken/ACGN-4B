#!/usr/bin/env python3
"""Paired v3.7 hard-residual QLoRA. Only hard-b sees audited ReST-EM examples."""

import time

INVOKED = time.monotonic()

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import gzip
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from audit_pivot32 import require, rows
from frontier_feedback_audit import replay_tokenizer
from replicate import ROOT, RECEIPT, SEED, digest, read, validate_model
from rl.equality_explorer import qlora_train as qwen
from rl.equality_explorer.exclusion_decode import validated_body
from rl.equality_explorer.hybrid_neural import prompt_digest
from rl.equality_explorer.verifier_build import verify_build
from v37_bank import CLASSES, COMMIT, NORMALIZER, RELEASE, STUDY as BASELINE
from v37_embargo import OUT as EMBARGO
from v37_hard_policy import advantages, replay, replay_masks, sample_group, training_prompt
from v37_hard_reward import HardOracle, RECIPE
from v37_hard_screen import load_curriculum, OUT as SCREEN
from v37_model import validated_index
from v37_next_native import seal, validate
from v37_next_search import search_settings
from v37_train import initialize_with_receipt, PIPELINE

ARMS = ("hard-a", "hard-b")
STEPS = 706
GROUP = 8
SETTINGS = dict(
    steps=STEPS,
    samples=GROUP,
    rank=16,
    seed=SEED,
    temperature=0.8,
    max_new_tokens=96,
    max_length=2048,
    pivot_reserve=144,
    lr=1e-6,
    kl_beta=0.02,
    grad_clip=1.0,
    optimizer="AdamW",
    betas=[0.9, 0.95],
    weight_decay=0.0,
    checkpoint_every=16,
    rest=dict(
        arm="hard-b",
        epochs=1,
        batch=4,
        lr=5e-7,
        kl_beta=0.05,
        order="provided",
        loss="mean per target token, including EOS",
        reset_optimizer=True,
    ),
    correctness_policy="verified-z3-tiered",
    acgn_commit=COMMIT,
    verifier_pipeline=PIPELINE,
)
SOURCE_KEYS = ("id", "group", "context", "source", "origin", "input_key", "source_norm", "teacher_keys")


def pinned(path):
    path = Path(path).resolve()
    return dict(path=str(path.relative_to(ROOT)), sha256=digest(path))


def training_plan(curriculum_path, demonstrations_path):
    """Embed this result in design.json under training, before either model is loaded."""
    sources = [
        *(
            ROOT / "scripts" / name
            for name in (
                "v37_hard_train.py",
                "v37_hard_policy.py",
                "v37_hard_reward.py",
                "v37_hard_screen.py",
                "v37_embargo.py",
                "v37_train.py",
                "v37_law_quality.py",
                "v37_timeout.py",
                "v37_cpu.py",
                "v37_model.py",
                "v37_audit_native.py",
                "frontier_model.py",
                "frontier_meter.py",
                "symmetric_rlvr.py",
            )
        ),
        *(
            ROOT / "rl/equality_explorer" / name
            for name in (
                "qlora_train.py",
                "exclusion_decode.py",
                "hybrid_neural.py",
                "rewrite_retrieval.py",
                "rewrite_normalizer.py",
                "score_exclusion.py",
                "verifier.py",
                "transfer_check.py",
            )
        ),
    ]
    return dict(
        curriculum=pinned(curriculum_path),
        demonstrations=pinned(demonstrations_path),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
        base_receipt_sha256=digest(RECEIPT),
        revision=read(RECEIPT)["revision"],
        verifier_build_sha256=digest(CLASSES.parent / "build.json"),
        normalizer_sha256=digest(NORMALIZER / "build.json"),
        embargo_sha256=digest(EMBARGO / "SHA256SUMS"),
        screen_sha256=digest(SCREEN / "SHA256SUMS"),
        training_bank_sha256=digest(BASELINE / "retrieval/initial-bank.jsonl.gz"),
        packages={n: version(n) for n in ("torch", "transformers", "peft", "bitsandbytes", "z3-solver")},
        cuda_runtime=torch.version.cuda,
        settings=SETTINGS,
        reward=RECIPE,
        objective="RLOO with all-sampled path masks. Cap ineligible advantages at zero. "
        "Exact forward KL to the adapter-disabled NF4 base on the same masked token support.",
        initialization="Both arms start from identical rank-16 LoRA initialization with zero B matrices. "
        "Only hard-b receives ReST examples before the shared 706-step RLVR schedule.",
        accounting="One optimizer step per group, including zero gradients reported separately. "
        "CUDA events bound model load, grouped generation and gradient replay separately.",
    )


def data_checks(curriculum, demos, available):
    require(
        len(curriculum) == len({r["input_key"] for r in curriculum}) == STEPS,
        "Need 706 distinct training predicates",
    )
    for row in curriculum + demos:
        ref = available.get(row["input_key"])
        require(
            ref and ref["split"] == "train" and all(row[k] == ref[k] for k in SOURCE_KEYS),
            "Nontraining input or changed teacher exclusions",
        )
    require(
        all(available[r["input_key"]]["status"] == "dead" for r in curriculum)
        and all(available[r["input_key"]]["status"] in {"dead", "multihop"} for r in demos),
        "RLVR requires CPU-dead sources and ReST requires CPU-dead or multihop sources",
    )
    require(
        all(not r.get("rejected_attempt") and not r.get("candidate") for r in curriculum),
        "Expert transitions are disallowed in the RLVR curriculum",
    )
    keys = defaultdict(set)
    for row in demos:
        norm, key = row["normalized_candidate"], row["input_key"]
        rejected = row["rejected_attempt"]
        require(
            norm
            and norm not in {row["source_norm"], *row["teacher_keys"]}
            and norm not in keys[key]
            and row["candidate"].strip()
            and (rejected is None or (rejected.strip() and rejected != row["candidate"])),
            "Duplicate, teacher, identity, or invalid ReST transition",
        )
        keys[key].add(norm)
    require(keys and min(map(len, keys.values())) >= 2, "Need multiple escapes per expert input")
    require(
        {r["rejected_attempt"] is None for r in demos} == {False, True},
        "Need both ordinary and CanDis-refusal transitions",
    )


def load_data(study):
    design = read(study / "design.json")
    t = design["training"]
    for name, expected in design["evidence_sha256"].items():
        require(digest(BASELINE.parent / name / "SHA256SUMS") == expected, f"Changed dependency: {name}")
    validate(BASELINE.parent / "hard-experts", design["evidence_sha256"]["hard-experts"])
    curriculum_path, demo_path = (ROOT / t[k]["path"] for k in ("curriculum", "demonstrations"))
    require(
        t == training_plan(curriculum_path, demo_path) and design["search"] == search_settings(),
        "Training recipe, inputs, software or evaluation interface changed",
    )
    require(
        verify_build(CLASSES, NORMALIZER, RELEASE)["build"]["acgn"]["commit"] == COMMIT,
        "Incorrect verifier release",
    )
    available = {
        r["input_key"]: r for r in load_curriculum()
    }  # replays embargo checks before the retrieval index exists
    curriculum, demos = list(rows(curriculum_path)), list(rows(demo_path))
    data_checks(curriculum, demos, available)
    index, report = validated_index(BASELINE)
    require(report["build_report"]["entries"] == 733, "Changed BM25 bank")
    return curriculum, demos, index


def prepare_inputs(tokenizer, stops, index, curriculum, demos):
    """Build prompts solely from the allowed public fields and any registered prior rejection."""

    def encode(row, expert):
        public = {k: row[k] for k in ("id", "source", "group", "input_key", "context")}
        if expert:
            public.update(rejected_attempt=row["rejected_attempt"])
        ids, examples = training_prompt(tokenizer, index, public)
        receipt = dict(
            id=row["id"],
            input_key=row["input_key"],
            prompt_sha256=prompt_digest(ids),
            prompt_tokens=len(ids),
            bm25_example_ids=examples,
        )
        if expert:
            target = tokenizer.encode(row["candidate"], add_special_tokens=False) + [tokenizer.eos_token_id]
            require(
                1 < len(target) <= SETTINGS["max_new_tokens"] and not set(target[:-1]).intersection(stops),
                "ReST target exceeds the horizon or contains a stop",
            )
            receipt.update(
                target_ids=target,
                normalized_candidate=row["normalized_candidate"],
                refusal_conditioned=row["rejected_attempt"] is not None,
            )
        return row, ids, receipt

    return ([encode(r, False) for r in curriculum], [encode(r, True) for r in demos])


def trajectory(arm, groups, demos):
    if arm == "hard-b":
        batch = SETTINGS["rest"]["batch"]
        for i in range(0, len(demos), batch):
            yield "rest", i // batch + 1, demos[i : i + batch]
    for i, group in enumerate(groups, 1):
        yield "rl", i, [group]


def seed_group(step, row):
    return [qwen.stable_seed(SEED, "hard-rloo-v1", step, row["input_key"], i) for i in range(GROUP)]


def device_time(fn):
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    begin.record()
    data = fn()
    end.record()
    end.synchronize()
    return data, begin.elapsed_time(end) / 1000.0


def optimizer_for(model, stage):
    config = SETTINGS["rest"] if stage == "rest" else SETTINGS
    return torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=config["lr"],
        betas=tuple(SETTINGS["betas"]),
        weight_decay=SETTINGS["weight_decay"],
    )


def optimize(model, optimizer, samples, divisor, beta):
    model.train()
    stats = [
        replay(model, ids, path, mask, adv, beta, SETTINGS["temperature"], divisor)
        for ids, path, mask, adv in samples
    ]
    params = [p for p in model.parameters() if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(params, SETTINGS["grad_clip"], error_if_nonfinite=True))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(
        loss=math.fsum(v[0] for v in stats) / divisor,
        kl_sum=math.fsum(v[2] for v in stats),
        tokens=sum(len(path) for _, path, _, _ in samples),
        gradient_norm=norm,
        replayed_logprob_sums=[v[1] for v in stats],
    )


def rollout(model, tokenizer, stops, oracle, step, group):
    row, ids, receipt = group
    seeds = seed_group(step, row)
    generated, cuda = device_time(lambda: sample_group(model, tokenizer, ids, seeds, stops, SETTINGS))
    texts, paths, stopped, masks = generated
    scores, controller = oracle.score_group(row, texts)
    require([s["candidate"] for s in scores] == texts, "Scoring changed the rollout order")
    raw, adv = advantages(scores)
    receipt = dict(
        **receipt,
        seeds=seeds,
        token_ids=paths,
        stopped=stopped,
        masks=masks,
        scores=scores,
        controller=controller,
        rewards=[s["reward"] for s in scores],
        raw_advantages=raw,
        advantages=adv,
        sampling_cuda_s=cuda,
    )
    return receipt, [(ids, path, mask, a) for path, mask, a in zip(paths, masks, adv, strict=True)]


def update(model, tokenizer, stops, oracle, optimizer, stage, step, batch):
    if stage == "rest":
        samples = [(ids, entry["target_ids"], [], 1.0) for _, ids, entry in batch]
        receipt = dict(examples=[entry for _, _, entry in batch], sampling_cuda_s=0.0)
        divisor = sum(len(path) for _, path, _, _ in samples)
        beta = SETTINGS["rest"]["kl_beta"]
    else:
        receipt, samples = rollout(model, tokenizer, stops, oracle, step, batch[0])
        divisor, beta = GROUP, SETTINGS["kl_beta"]
    stats, cuda = device_time(lambda: optimize(model, optimizer, samples, divisor, beta))
    return dict(stage=stage, step=step, **receipt, **stats, replay_cuda_s=cuda)


def counts(event):
    total = Counter(
        steps=1,
        tokens=event["tokens"],
        zero_gradient_steps=int(event["gradient_norm"] == 0.0),
        training_cuda_s=event["sampling_cuda_s"] + event["replay_cuda_s"],
    )
    if event["stage"] == "rest":
        total.update(rest_updates=1, rest_examples=len(event["examples"]))
    else:
        ctl = event["controller"]
        total.update(
            groups=1,
            updates=1,
            draws=GROUP,
            sat_calls=ctl["sat_calls"],
            typed=ctl["typed_draws"],
            typed_repeats=ctl["typed_repeats"],
            credited_keys=len({s["normalized_candidate"] for s in event["scores"] if s["can_reinforce"]}),
            clamped=sum(a != b for a, b in zip(event["raw_advantages"], event["advantages"], strict=True)),
            zero_gradient_groups=int(event["gradient_norm"] == 0.0),
        )
    return total


def recipe(study, arm, curriculum):
    return dict(
        arm=arm,
        design_sha256=digest(study / "design.json"),
        trainer_sha256=digest(Path(__file__)),
        settings=SETTINGS,
        base_revision=read(RECEIPT)["revision"],
        base_receipt_sha256=digest(RECEIPT),
        ordered_inputs_sha256=prompt_digest([r["input_key"] for r in curriculum]),
    )


def parameter_digest(weights):
    result = sha256()
    for key, value in sorted(weights.items()):
        value = value.detach().cpu().contiguous()
        result.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
        result.update(value.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def checkpoint(out, model, optimizer, oracle, progress):
    from peft import get_peft_model_state_dict

    path = out / "checkpoint.pt"
    tmp = path.with_suffix(".partial")
    ledger = out / "training.jsonl"
    torch.save(
        dict(
            progress=progress,
            adapter=get_peft_model_state_dict(model),
            optimizer=optimizer.state_dict() if optimizer else None,
            oracle=oracle.state_dict(),
            offset=ledger.stat().st_size,
            ledger_sha256=digest(ledger),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            python_rng=random.getstate(),
        ),
        tmp,
    )
    tmp.replace(path)


def restore_ledger(path, state):
    """Bind a checkpoint to an exact prefix, preserving any interrupted suffix separately."""
    offset = state["offset"]
    with path.open("r+b") as f:
        data = f.read(offset)
        require(
            len(data) == offset
            and sha256(data).hexdigest() == state["ledger_sha256"]
            and data.count(b"\n") == state["progress"]["completed"],
            "Checkpoint ledger prefix mismatch",
        )
        tail = f.read()
        if tail:
            archive = path.with_name(f"uncommitted-{time.time_ns()}.partial")
            with archive.open("xb") as old:
                old.write(tail)
            f.truncate(offset)
            return dict(bytes=len(tail), sha256=sha256(tail).hexdigest(), prefix_bytes=offset)
    return None


def fresh_or_resume(out, manifest, resume, model, info, oracle):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    ledger = out / "training.jsonl"
    progress = dict(
        manifest=manifest,
        initial=info["initial_adapter"],
        completed=0,
        stage=None,
        counts={},
        rest_adapter_sha256=None,
        elapsed_s=0.0,
        startup_cuda_s=0.0,
        resumed=[],
    )
    if not resume:
        ledger.touch(exist_ok=False)
        checkpoint(out, model, None, oracle, progress)
        return progress, None
    require(not read(out / "report.json")["complete"], "Refusing to resume completed training")
    state = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    progress = state["progress"]
    require(
        progress["manifest"] == manifest and progress["initial"] == info["initial_adapter"],
        "Wrong design, training schedule or LoRA initializer for resume",
    )
    set_peft_model_state_dict(model, state["adapter"])
    require(
        parameter_digest(get_peft_model_state_dict(model)) == parameter_digest(state["adapter"]),
        "Incorrect adapter restoration",
    )
    optimizer = None
    if state["optimizer"] is not None:
        optimizer = optimizer_for(model, progress["stage"])
        optimizer.load_state_dict(state["optimizer"])
    oracle.load_state_dict(state["oracle"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    tail = restore_ledger(ledger, state)
    progress["resumed"].append(dict(after=progress["completed"], uncommitted_tail=tail))
    return progress, optimizer


def train(out, base, manifest, resume, jobs, tokenizer_stops):
    from peft import get_peft_model_state_dict

    validate_model(base, download=False)
    out.mkdir(exist_ok=resume, parents=True)
    torch.manual_seed(SEED)
    random.seed(SEED)
    settings = SimpleNamespace(
        stage="rl", base=base, revision=manifest["base_revision"], adapter=None, rank=SETTINGS["rank"]
    )
    load = initialize_with_receipt(qwen.load_model)
    (model, tokenizer, info), startup_cuda = device_time(lambda: load(settings, digest(RECEIPT)))
    require(
        not any(isinstance(m, torch.nn.Dropout) and m.p for m in model.modules()),
        "Replay requires a dropout-free policy",
    )
    ids = model.generation_config.eos_token_id
    require(
        set([ids] if isinstance(ids, int) else ids) | {tokenizer.eos_token_id} == set(tokenizer_stops),
        "Generation stop IDs differ from frozen parser",
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    report = dict(
        **manifest,
        stage="rl",
        algorithm="RLOO",
        info=info,
        reference="frozen adapter-disabled NF4 base",
        complete=False,
    )
    if not resume:
        qwen.write_json(out / "report.json", report)
    with HardOracle() as oracle:
        progress, optimizer = fresh_or_resume(out, manifest, resume, model, info, oracle)
        progress["startup_cuda_s"] += startup_cuda
        carried_wall = progress["elapsed_s"]
        cumulative = Counter(progress["counts"])
        first = progress["completed"]
        require(
            first <= len(jobs)
            and oracle.visited
            == {batch[0][0]["input_key"] for stage, step, batch in jobs[:first] if stage == "rl"},
            "Unexpected verifier history",
        )
        with (out / "training.jsonl").open("a") as stream:
            for i, (stage, step, batch) in enumerate(jobs[first:], first + 1):
                if progress["stage"] != stage:
                    optimizer = optimizer_for(model, stage)
                start = time.monotonic()
                event = update(model, tokenizer, tokenizer_stops, oracle, optimizer, stage, step, batch)
                cumulative.update(counts(event))
                event.update(
                    seconds=time.monotonic() - start,
                    wall_s=carried_wall + time.monotonic() - INVOKED,
                    sat_calls=cumulative["sat_calls"],
                    cuda_s=progress["startup_cuda_s"] + cumulative["training_cuda_s"],
                )
                qwen.log_row(stream, event)
                progress.update(completed=i, stage=stage, counts=dict(cumulative), elapsed_s=event["wall_s"])
                boundary = i == len(jobs) or jobs[i][0] != stage
                if boundary and stage == "rest":
                    progress["rest_adapter_sha256"] = parameter_digest(get_peft_model_state_dict(model))
                if boundary or i % SETTINGS["checkpoint_every"] == 0:
                    os.fsync(stream.fileno())
                    checkpoint(out, model, optimizer, oracle, progress)
                if step == 1 or step % 8 == 0 or boundary:
                    print(
                        f"{manifest['arm']} {stage} step {step} ({i}/{len(jobs)}) {dict(cumulative)}",
                        flush=True,
                    )
    require(
        cumulative["groups"] == cumulative["updates"] == STEPS and cumulative["draws"] == STEPS * GROUP,
        "Incomplete training",
    )
    model.save_pretrained(out / "adapter", safe_serialization=True)
    report.update(
        complete=True,
        **dict(cumulative),
        resumptions=progress["resumed"],
        rest_adapter_sha256=progress["rest_adapter_sha256"],
        ledger_sha256=digest(out / "training.jsonl"),
        startup_cuda_s=progress["startup_cuda_s"],
        elapsed_wall_s=carried_wall + time.monotonic() - INVOKED,
        cuda_s=progress["startup_cuda_s"] + cumulative["training_cuda_s"],
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        adapter_sha256=digest(out / "adapter/adapter_model.safetensors"),
        adapter_config_sha256=digest(out / "adapter/adapter_config.json"),
    )
    qwen.write_json(out / "report.json", report)


def verify_event(event, expected, tokenizer, stops, scale):
    stage, step, batch = expected
    require(
        event["stage"] == stage
        and event["step"] == step
        and event["gradient_norm"] >= 0.0
        and event["replay_cuda_s"] > 0.0,
        "Wrong training order or cost",
    )
    receipts = [r for _, _, r in batch]
    if stage == "rest":
        require(
            event["examples"] == receipts
            and event["sampling_cuda_s"] == 0.0
            and event["tokens"] == sum(len(r["target_ids"]) for r in receipts),
            "Changed ReST target",
        )
        return scale
    from copy import deepcopy
    from v37_hard_reward import group_credit

    row, ids, receipt = batch[0]
    paths = event["token_ids"]
    require(
        len(paths) == GROUP
        and event["seeds"] == seed_group(step, row)
        and all(event[k] == v for k, v in receipt.items())
        and event["sampling_cuda_s"] > 0.0
        and event["tokens"] == sum(map(len, paths))
        and replay_masks(paths, stops, SETTINGS["max_new_tokens"]) == event["masks"],
        "Changed RLVR prompt, seed, token budget or mask",
    )
    for path, stopped, score in zip(paths, event["stopped"], event["scores"], strict=True):
        validated_body(
            dict(token_ids=path, stopped=stopped, candidate=score["candidate"]),
            tokenizer,
            stops,
            SETTINGS["max_new_tokens"],
        )
    scores = deepcopy(event["scores"])
    controller = group_credit(scores, scale)
    require(
        scores == event["scores"]
        and event["rewards"] == [s["reward"] for s in scores]
        and all(event["controller"][k] == v for k, v in controller.items())
        and advantages(scores) == (event["raw_advantages"], event["advantages"]),
        "Changed RLVR credit",
    )
    return controller["next_repeat_scale"]


def audit(folder, jobs, manifest, tokenizer, stops):
    report = read(folder / "report.json")
    ledger = folder / "training.jsonl"
    if ledger.is_file():
        ledger_sha = digest(ledger)
    else:
        ledger = folder / "training.jsonl.gz"
        ledger_sha = sha256(gzip.decompress(ledger.read_bytes())).hexdigest()
    require(
        report["complete"]
        and all(report[k] == v for k, v in manifest.items())
        and report["info"]["initial_adapter"]["all_B_zero"]
        and bool(report["rest_adapter_sha256"]) == (manifest["arm"] == "hard-b")
        and digest(folder / "adapter/adapter_model.safetensors") == report["adapter_sha256"]
        and digest(folder / "adapter/adapter_config.json") == report["adapter_config_sha256"]
        and ledger_sha == report["ledger_sha256"],
        "Model or ledger does not match its training receipt",
    )
    curve = [dict(stage="start", step=0, wall_s=0.0, sat_calls=0, cuda_s=0.0)]
    total = Counter()
    scale = HardOracle().state_dict()["repeat_scale"]
    for expected, event in zip(jobs, rows(ledger), strict=True):
        scale = verify_event(event, expected, tokenizer, stops, scale)
        total.update(counts(event))
        point = {k: event[k] for k in ("stage", "step", "wall_s", "sat_calls", "cuda_s")}
        require(
            all(point[k] >= curve[-1][k] for k in ("wall_s", "sat_calls", "cuda_s"))
            and point["sat_calls"] == total["sat_calls"],
            "Invalid resource curve",
        )
        curve.append(point)
    require(
        total["updates"] == STEPS
        and total["draws"] == STEPS * GROUP
        and total["sat_calls"] > 0
        and all(report[k] == v for k, v in total.items())
        and math.isclose(report["cuda_s"], total["training_cuda_s"] + report["startup_cuda_s"])
        and report["elapsed_wall_s"] >= curve[-1]["wall_s"]
        and report["cuda_s"] >= curve[-1]["cuda_s"],
        "Invalid training totals",
    )
    curve.append(
        dict(
            stage="finish",
            step=STEPS,
            wall_s=report["elapsed_wall_s"],
            sat_calls=report["sat_calls"],
            cuda_s=report["cuda_s"],
        )
    )
    return curve


def publish(work, target, jobs, manifest, tokenizer, stops):
    require(not target.exists(), "Refusing to overwrite a sealed training arm")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "stage"
        (folder / "adapter").mkdir(parents=True)
        for name in ("report.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
            shutil.copyfile(work / name, folder / name)
        with (work / "training.jsonl").open("rb") as orig, (folder / "training.jsonl.gz").open("wb") as out:
            with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as dst:
                shutil.copyfileobj(orig, dst)
        curve = audit(folder, jobs, manifest, tokenizer, stops)
        qwen.write_json(folder / "resource-curves.json", curve)
        seal(folder)
        folder.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "train", "seal", "audit"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    study, base = args.study.resolve(), args.base.resolve()
    work = (args.work or ROOT / "build/v3.7-next" / study.name / "training").resolve() / args.arm
    target = study / "training" / args.arm
    for path in (work, target):
        require(
            not any(
                path.resolve().is_relative_to(p)
                for p in (
                    ROOT / "evidence/v3.6",
                    BASELINE,
                    BASELINE.parent / "trained-multiseed",
                )
            ),
            "Sealed baseline is read-only",
        )
    require(not work.is_relative_to(study), "Keep the working ledger outside the study")
    curriculum, demos, index = load_data(study)
    tokenizer, stops = replay_tokenizer(base)
    groups, prepared = prepare_inputs(
        tokenizer, stops, index, curriculum, demos if args.arm == "hard-b" else []
    )
    jobs = list(trajectory(args.arm, groups, prepared))
    manifest = recipe(study, args.arm, curriculum)
    print(
        f"Verified {len(groups)} groups and {len(prepared)} demonstrated rewrites for {args.arm}", flush=True
    )
    if args.stage == "check":
        return
    if args.stage == "audit":
        validate(target)
        curve = audit(target, jobs, manifest, tokenizer, stops)
        require(curve == read(target / "resource-curves.json"), "Resource replay differs")
    else:
        require(not target.exists(), "Training arm is already sealed")
        if args.stage == "train":
            train(work, base, manifest, args.resume, jobs, stops)
        publish(work, target, jobs, manifest, tokenizer, stops)
    print(f"Verified {target}", flush=True)


if __name__ == "__main__":
    main()
