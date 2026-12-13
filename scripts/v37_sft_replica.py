"""Seal the completed, same-recipe SFT replica after detecting CUDA training drift."""

import argparse
import gzip
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from safetensors.torch import load_file
import torch

from audit_pivot32 import file_hash, read, require, rows, write
from v37_next_native import seal, validate
from v37_hard_train import parameter_digest
from v37_sft_restore import ORIGINAL, OUT, WORK, compare, logged_values, spec

AMENDMENT = ORIGINAL.parents[2] / "followup-controls/replica-amendment.json"


def design():
    require(read(AMENDMENT)["comparison"] == "matched-replica", "Missing explicit replica amendment")
    return dict(
        comparison="matched-replica",
        checkpoint="after the supervised prefix and before any RLVR",
        exact_attempt=spec(),
        amendment_sha256=file_hash(AMENDMENT),
        script_sha256=file_hash(Path(__file__)),
        limitation="The original pre-RLVR adapter was overwritten. Even with identical supervision, "
        "the fixed-checkpoint contrast includes training variation and cannot isolate RLVR.",
    )


def verify_steps(trajectory, original):
    curve, diff = compare(trajectory, original, len(original))
    require(
        all(
            a["tokens"] == b["tokens"]
            and a["replay_cuda_s"] > 0
            and math.isfinite(a["loss"])
            and math.isfinite(a["kl_sum"])
            and math.isfinite(a["gradient_norm"])
            and a["gradient_norm"] >= 0
            for a, b in zip(trajectory, original, strict=True)
        ),
        "Invalid step",
    )
    require(
        all(
            a["wall_s"] < b["wall_s"] and a["cuda_stream_s"] < b["cuda_stream_s"]
            for a, b in zip(curve, curve[1:])
        ),
        "Missing time attribution",
    )
    a, b = logged_values(original[0]), logged_values(trajectory[0])
    changed = sorted(k for k in a if a[k] != b[k])
    require(
        changed == ["gradient_norm"] and a.keys() == b.keys(),
        "First step differs before gradient calculation",
    )
    return curve, dict(
        first_step_forward_equal=True,
        changed_step_one_fields=changed,
        original_step_one_gradient_norm=a["gradient_norm"],
        replica_step_one_gradient_norm=b["gradient_norm"],
        step_one_gradient_delta=b["gradient_norm"] - a["gradient_norm"],
        original_step_two_loss=original[1]["loss"],
        replica_step_two_loss=trajectory[1]["loss"],
        matched_example_records=sum(len(x["examples"]) for x in trajectory),
        numeric_differences=len(diff),
        interpretation="The observed first divergence is in the gradient norm. This is consistent "
        "with nondeterministic CUDA backward computation with BF16, without identifying a specific kernel.",
    )


def summarize(folder):
    source = read(ORIGINAL / "report.json")
    checkpoint = folder / "adapter/adapter_model.safetensors"
    tensor_hash = parameter_digest(load_file(checkpoint))
    require(tensor_hash != source["rest_adapter_sha256"], "Exact checkpoint must use the exact path")
    original = [r for r in rows(ORIGINAL / "training.jsonl.gz") if r["stage"] == "rest"]
    require(len(original) == source["rest_updates"] == 2732, "Changed supervision")
    training = list(rows(folder / "training.jsonl.gz"))
    curve, drift = verify_steps(training, original)
    start = read(folder / "initial.json")
    require(
        not start["complete"]
        and all(
            start[k] == source[k]
            for k in (
                "settings",
                "arm",
                "trainer_sha256",
                "design_sha256",
                "base_revision",
                "base_receipt_sha256",
                "ordered_inputs_sha256",
                "info",
            )
        ),
        "Different initialization or recipe",
    )
    require(
        drift["matched_example_records"] == source["rest_examples"] == 10926,
        "Incomplete supervised prefix",
    )
    return curve, dict(
        arm="sft-only",
        stage="sft",
        algorithm="SFT",
        complete=True,
        replica=True,
        updates=len(original),
        groups=0,
        draws=0,
        rest_examples=source["rest_examples"],
        base_revision=start["base_revision"],
        base_receipt_sha256=start["base_receipt_sha256"],
        rest_adapter_sha256=tensor_hash,
        original_rest_adapter_sha256=source["rest_adapter_sha256"],
        adapter_sha256=file_hash(checkpoint),
        adapter_config_sha256=file_hash(folder / "adapter/adapter_config.json"),
        settings=dict(correctness_policy=None, rest=start["settings"]["rest"]),
        info=start["info"],
        drift=drift,
        elapsed_wall_s=curve[-1]["wall_s"],
        cuda_s=curve[-1]["cuda_stream_s"],
        sat_calls=0,
    )


def verify(folder=OUT):
    validate(folder)
    require(design() == read(folder / "design.json"), "Replica source or plan changed")
    curve, report = summarize(folder)
    require(
        curve == read(folder / "resource-curves.json") and report == read(folder / "report.json"),
        "Changed training trace, weights, or recipe",
    )
    print("Verified 2,732 SFT-only updates, replica digest", report["rest_adapter_sha256"])


def publish():
    require(not OUT.exists(), "Refusing to replace a sealed checkpoint")
    work = WORK / "work"
    plan = design()
    require(read(WORK / "design.json") == plan["exact_attempt"], "Changed replay request")
    state = torch.load(work / "checkpoint.pt", weights_only=True, map_location="cpu")
    progress = state["progress"]
    require(
        progress["completed"] == progress["counts"]["rest_updates"] == 2732
        and progress["stage"] == "rest"
        and not progress["resumed"]
        and progress["counts"].get("groups", 0) == 0
        and not state["oracle"]["visited"]
        and file_hash(work / "training.jsonl") == state["ledger_sha256"]
        and state["offset"] == (work / "training.jsonl").stat().st_size
        and parameter_digest(state["adapter"]) == progress["rest_adapter_sha256"],
        "Incomplete or mismatched optimizer checkpoint",
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        folder = Path(tmp) / OUT.name
        (folder / "adapter").mkdir(parents=True)
        write(folder / "design.json", plan)
        shutil.copyfile(work / "report.json", folder / "initial.json")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(work / "adapter" / name, folder / "adapter" / name)
        with (work / "training.jsonl").open("rb") as source, (folder / "training.jsonl.gz").open(
            "wb"
        ) as dst:
            with gzip.GzipFile(filename="", mode="wb", fileobj=dst, mtime=0) as z:
                shutil.copyfileobj(source, z)
        curve, report = summarize(folder)
        require(
            report["rest_adapter_sha256"] == progress["rest_adapter_sha256"],
            "Serialized adapter differs from optimizer checkpoint",
        )
        write(folder / "resource-curves.json", curve)
        write(folder / "report.json", report)
        write(
            folder / "boundary.json",
            dict(
                checkpoint_sha256=file_hash(work / "checkpoint.pt"),
                ledger_sha256=state["ledger_sha256"],
                rest_adapter_sha256=progress["rest_adapter_sha256"],
                exact_match=False,
                stage="rest",
                completed=progress["completed"],
                decision="The exact-restore guard stopped before evaluation. Retain the entire completed "
                "supervised prefix under the separately authorized replica protocol.",
                deletion_ledger=[],
                note="No partial training run discarded. The optimizer checkpoint is local.",
            ),
        )
        seal(folder)
        verify(folder)
        folder.rename(OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish-matched-replica", action="store_true")
    if cli.parse_args().publish_matched_replica:
        publish()
    else:
        verify()
