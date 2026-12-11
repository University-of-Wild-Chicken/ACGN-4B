#!/usr/bin/env python3
"""Train the registered standard and escape RLOO policies with live CanDis v3.7 feedback."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl.equality_explorer.verifier_build import verify_build
from scripts import replicate, symmetric_rlvr
from v37_bank import BUILD, CLASSES, COMMIT, NORMALIZER, RELEASE, SEMANTIC

STUDY = ROOT / "evidence/v3.7/trained-multiseed"
POLICIES = {"rloo-all": "all-verified", "escape-all": "candis-escape"}
PIPELINE = "canonical-alloy-pipeline-v45-projected-support"
OLD_PROTOCOL = ROOT / "evidence/v3.6/escape-training/protocol.json"
SCHEDULE = "bd78d6e1192fba1a00911307c60453d2b4dc3316e1ca20feaf2d3421785a17b3"
TRAINER = "10dd5a11541b9d0fdef68e1e12f4f8660fcfda58ff3cbd0a321bc7d8a54fe59c"


@contextmanager
def native_v37():
    # The original trainer and its reference audit import these four paths from replicate.
    with patch.multiple(replicate, CLASSES=CLASSES, RELEASE=RELEASE, NORMALIZER=NORMALIZER, SEMANTIC=SEMANTIC):
        yield


def initialize_with_receipt(load):
    def checked(args, receipt):
        if getattr(args, "adapter", None) is not None or args.stage != "rl":
            raise ValueError("Expected direct RLVR from the base")
        model, tokenizer, info = load(args, receipt)
        initial = sha256()
        counts = {"lora_A": 0, "lora_B": 0}
        for name, parameter in sorted(model.named_parameters(), key=lambda pair: pair[0]):
            if not parameter.requires_grad:
                continue
            kind = next((k for k in counts if f".{k}." in name), None)
            if kind is None:
                raise ValueError(f"Unexpected trainable parameter: {name}")
            tensor = parameter.detach().cpu().contiguous()
            if kind == "lora_B" and torch.count_nonzero(tensor).item():
                raise ValueError(f"Untuned LoRA contribution is nonzero at {name}")
            initial.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")).encode() + b"\n")
            initial.update(tensor.view(torch.uint8).numpy().tobytes())
            counts[kind] += 1
        if not counts["lora_A"] or counts["lora_B"] != counts["lora_A"]:
            raise ValueError("Unpaired LoRA projections")
        info["initial_adapter"] = {"sha256": initial.hexdigest(), **counts, "all_B_zero": True}
        return model, tokenizer, info

    return checked


def train(arm, base, work, resume):
    native = verify_build(CLASSES, NORMALIZER, RELEASE)
    if native["build"]["acgn"]["commit"] != COMMIT:
        raise ValueError("Incorrect native release")
    if replicate.digest(Path(symmetric_rlvr.__file__)) != TRAINER:
        raise ValueError("Historical RLOO optimizer implementation changed")
    settings = dict(replicate.read(OLD_PROTOCOL)["matched_settings"])
    del settings["stage"], settings["revision"]
    inputs = work / "inputs"
    replicate.prepare(inputs)
    with native_v37():
        replicate.audit(inputs)
        args = SimpleNamespace(
            base=base, work=inputs, output=work / arm, resume=resume,
            checkpoint_every=16, correctness_policy=POLICIES[arm],
            acgn_commit=COMMIT, verifier_pipeline=PIPELINE,
            verifier_build_sha256=replicate.digest(BUILD / "verifier/build.json"),
            qualification="matched v3.7 train input and blind teacher digest audit passed",
            driver_sha256=replicate.digest(Path(__file__)),
            **settings,
        )
        with patch.object(symmetric_rlvr.qwen, "load_model", initialize_with_receipt(symmetric_rlvr.qwen.load_model)):
            result = symmetric_rlvr.train(args)
    if result["ordered_inputs_sha256"] != SCHEDULE:
        raise ValueError("Training order differs from the paired v3.6 schedule")
    return result


def seal(arm, source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    report = replicate.read(source / "report.json")
    chosen = report["settings"]
    if not (
        report["complete"] and report["groups"] == report["updates"] == 706
        and report["draws"] == 5648 and report["ordered_inputs_sha256"] == SCHEDULE
        and report["trainer_sha256"] == TRAINER and chosen["correctness_policy"] == POLICIES[arm]
        and chosen["acgn_commit"] == COMMIT and chosen["verifier_pipeline"] == PIPELINE
        and chosen["verifier_build_sha256"] == replicate.digest(BUILD / "verifier/build.json")
        and report["info"]["initial_adapter"]["all_B_zero"] and report["algorithm"] == "RLOO"
        and report["base_revision"] == replicate.read(replicate.RECEIPT)["revision"]
        and report["ledger_sha256"] == replicate.digest(source/"training.jsonl")
        and report["adapter_sha256"] == replicate.digest(source/"adapter/adapter_model.safetensors")
        and report["adapter_config_sha256"] == replicate.digest(source/"adapter/adapter_config.json")
    ):
        raise ValueError(f"Invalid finished training for {arm}")
    with (source/"training.jsonl").open() as stream:
        for step, line in enumerate(stream,1):
            sample = json.loads(line)
            if sample["step"] != step or len(sample["scores"]) != 8:
                raise ValueError("Invalid group ledger")
            for draw in sample["scores"]:
                decision = draw["verification"]
                if decision.get("pipeline") and decision["pipeline"] != PIPELINE:
                    raise ValueError("Non-v3.7 verdict")
                if draw["training_reward"]["novelty_reward"] and decision.get("pipeline") != PIPELINE:
                    raise ValueError("Unbound novelty reward")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/"sealed"
        (stage/"adapter").mkdir(parents=True)
        for name in ("adapter/adapter_config.json","adapter/adapter_model.safetensors","report.json"):
            shutil.copyfile(source/name,stage/name)
        with (source/"training.jsonl").open("rb") as original, (stage/"training.jsonl.gz").open("wb") as out:
            with gzip.GzipFile(filename="",mode="wb", fileobj=out, mtime=0) as compressed:
                shutil.copyfileobj(original, compressed)
        files = sorted(p for p in stage.rglob("*") if p.is_file())
        (stage/"SHA256SUMS").write_text("".join(f"{replicate.digest(p)}  {p.relative_to(stage)}\n" for p in files))
        stage.rename(destination)
    print(f"Sealed {arm}: {report['updates']} updates, adapter {report['adapter_sha256']}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("arm", choices=POLICIES)
    cli.add_argument("--base", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--seal-only", action="store_true")
    opts = cli.parse_args()
    source = opts.work.resolve()
    if not opts.seal_only:
        train(opts.arm, opts.base.resolve(), source, opts.resume)
    seal(opts.arm, source / opts.arm, opts.study.resolve() / "training" / opts.arm)
