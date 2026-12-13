"""Recover the exact Arm B adapter before any RLVR update from its sealed training prefix."""
import argparse
import gzip
import shutil
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import v37_hard_train as trainer
from audit_pivot32 import read, require, rows, write
from replicate import ROOT, digest
from v37_next_native import seal, validate

HARD = ROOT / "evidence/v3.7/hard-residual"
ORIGINAL = HARD / "training/hard-b"
OUT = HARD.parent / "sft-only/training/sft-only"
WORK = ROOT / "build/v3.7-next/sft-only/restore"
PARENT = "13e247d7f2d862cdf4c39c6bcad20f54afc8acdfd9a1dc890982ec747c4a1e8b"
TIMING = {"seconds", "wall_s", "sampling_cuda_s", "replay_cuda_s", "cuda_s"}


def spec():
    validate(HARD, PARENT)
    parent = read(ORIGINAL / "report.json")
    require(parent["complete"] and parent["rest_updates"] == 2732 and not parent["resumptions"],
            "Unexpected prefit receipt")
    return dict(
        parent_sha256=PARENT,
        parent_report_sha256=digest(ORIGINAL / "report.json"),
        script_sha256=digest(Path(__file__)),
        expected_tensor_sha256=parent["rest_adapter_sha256"],
        prefix=parent["rest_updates"],
        plan="Replay only the supervised training prefix. Stop at its last checkpoint. "
             "Require the exact parameter digest of Arm B before any RL step.",
        evaluation="Use 7497, 7498, 7499 and 5,192 neural draws plus 15,576 symbolic slots "
                   "per seed on the identical 409 inputs, with independent replay.",
    )


def logged_values(r):
    return {k: v for k, v in r.items() if k not in TIMING}


def compare(a, b, count):
    curve, mismatches = [], []
    for i, (event, original) in enumerate(zip(a, islice(b, count), strict=True), 1):
        require(
            event["stage"] == original["stage"] == "rest"
            and event["step"] == original["step"] == i
            and event["examples"] == original["examples"]
            and event["sat_calls"] == 0 and event["sampling_cuda_s"] == 0,
            "Pretraining prefix drift",
        )
        if logged_values(event) != logged_values(original):
            mismatches.append(i)
        curve.append(dict(step=i, wall_s=event["wall_s"], cuda_stream_s=event["cuda_s"], sat_calls=0))
    require(len(curve) == count, "Incomplete replay")
    return curve, mismatches


def verify(target=OUT):
    from safetensors.torch import load_file
    validate(target)
    design = spec()
    require(read(target / "design.json") == design, "Restore plan changed")
    report = read(target / "report.json")
    weights = target / "adapter/adapter_model.safetensors"
    original = read(ORIGINAL / "report.json")
    curve, diff = compare(rows(target / "training.jsonl.gz"), rows(ORIGINAL / "training.jsonl.gz"),
                          design["prefix"])
    require(
        report["complete"] and report["arm"] == "sft-only" and report["groups"] == 0
        and report["updates"] == design["prefix"] and report["rest_examples"] == original["rest_examples"]
        and report["info"]["initial_adapter"] == original["info"]["initial_adapter"]
        and report["base_revision"] == original["base_revision"]
        and report["base_receipt_sha256"] == original["base_receipt_sha256"]
        and report["adapter_sha256"] == digest(weights)
        and report["adapter_config_sha256"] == digest(target / "adapter/adapter_config.json")
        and trainer.parameter_digest(load_file(weights)) == design["expected_tensor_sha256"]
        == report["rest_adapter_sha256"]
        and curve == read(target / "resource-curves.json") and diff == report["numeric_differences"],
        "Checkpoint or receipt differs from the sealed boundary",
    )
    print("Verified SFT boundary", report["rest_adapter_sha256"], "numeric differences:", len(diff))


class Boundary(Exception):
    """Normal stop before optimizer reset."""


def run(base, resume):
    design = spec()
    require(not OUT.exists(), "Refusing to overwrite a published control")
    work = WORK / "work"
    WORK.mkdir(exist_ok=True, parents=True)
    if resume:
        require(read(WORK / "design.json") == design, "Changed replay plan")
    else:
        require(not work.exists(), "Inspect any previous replay first")
        write(WORK / "design.json", design)
    original = read(ORIGINAL / "report.json")
    curriculum, demos, index = trainer.load_data(HARD)
    tokenizer, stops = trainer.replay_tokenizer(base)
    groups, prepared = trainer.prepare_inputs(tokenizer, stops, index, curriculum, demos)
    jobs = list(trainer.trajectory("hard-b", groups, prepared))[:design["prefix"]]
    require(all(stage == "rest" for stage, _, _ in jobs) and len(prepared) == original["rest_examples"],
            "Unexpected training jobs")
    manifest = trainer.recipe(HARD, "hard-b", curriculum)
    require(all(original[k] == v for k, v in manifest.items()), "Original recipe mismatch")
    save = trainer.checkpoint
    expected = list(islice(rows(ORIGINAL / "training.jsonl.gz"), design["prefix"]))

    def boundary(folder, model, optimizer, oracle, progress):
        save(folder, model, optimizer, oracle, progress)
        i = progress["completed"]
        if not i:
            return
        with (folder / "training.jsonl").open("rb") as f:
            import json
            f.seek(max(0, f.seek(0, 2) - 65536))
            event = json.loads(f.read().splitlines()[-1])
        print(f"Step {i}, exact event match {logged_values(event) == logged_values(expected[i-1])}")
        if i == design["prefix"]:
            require(progress["stage"] == "rest" and not oracle.visited, "Unexpected RL activity")
            model.save_pretrained(folder / "adapter", safe_serialization=True)
            print("Recovered parameter digest:", progress["rest_adapter_sha256"], flush=True)
            require(progress["rest_adapter_sha256"] == design["expected_tensor_sha256"],
                    "SFT parameters differ from original Arm B")
            raise Boundary

    with patch.object(trainer, "checkpoint", boundary):
        try:
            trainer.train(work, base, manifest, resume, jobs, stops)
        except Boundary:
            pass
        else:
            raise RuntimeError("Missed supervised checkpoint")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        folder = Path(tmp) / OUT.name
        (folder / "adapter").mkdir(parents=True)
        write(folder / "design.json", design)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(work / "adapter" / name, folder / "adapter" / name)
        with (work / "training.jsonl").open("rb") as source, (folder / "training.jsonl.gz").open("wb") as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0) as z:
                shutil.copyfileobj(source, z)
        curve, diff = compare(rows(folder / "training.jsonl.gz"), expected, design["prefix"])
        write(folder / "resource-curves.json", curve)
        initial = read(work / "report.json")
        report = dict(
            arm="sft-only", complete=True, stage="sft", algorithm="SFT", updates=design["prefix"],
            groups=0, rest_examples=len(prepared), rest_adapter_sha256=design["expected_tensor_sha256"],
            base_revision=initial["base_revision"], base_receipt_sha256=initial["base_receipt_sha256"],
            adapter_sha256=digest(folder / "adapter/adapter_model.safetensors"),
            adapter_config_sha256=digest(folder / "adapter/adapter_config.json"),
            info=initial["info"], settings=dict(correctness_policy=None, rest=initial["settings"]["rest"]),
            numeric_differences=diff, elapsed_wall_s=curve[-1]["wall_s"], cuda_s=curve[-1]["cuda_stream_s"],
        )
        write(folder / "report.json", report)
        seal(folder)
        verify(folder)
        folder.rename(OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if args.base:
        run(args.base.resolve(), args.resume)
    else:
        verify()
