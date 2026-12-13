#!/usr/bin/env python3
"""Continue the exact sealed SFT-only adapter with the frozen Hard B RLVR schedule."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import math
from pathlib import Path
from unittest.mock import patch

from audit_pivot32 import ROOT, file_hash, payload_hash, read, require, rows, write
from v37_next_native import validate
from v37_next_search import registration

ARM = "sft-rlvr"
V37 = ROOT / "evidence/v3.7"
PARENT, HARD, CHILD = (V37 / name for name in ("sft-only", "hard-residual", ARM))
SOURCE = PARENT / "training/sft-only"
TARGET = CHILD / "training" / ARM
BUILD = ROOT / "build/v3.7-next"
WORK = BUILD / ARM / "training" / ARM
TENSOR = "12eea0f50b94352e795782e6cca8adcc5b7a11bef4717866558df01605dfcf77"
PINS = {
    "sft-only": "d86e8b5b3639793ad315d3ae9c57ed2fec9eaa972ca8580744125fb0673808fc",
    "hard-residual": "13e247d7f2d862cdf4c39c6bcad20f54afc8acdfd9a1dc890982ec747c4a1e8b",
    "expanded-control": "ae0f63ee8668e01faf1cf020fed56c88a3cd5a70f90b57feb0724c454e1913a4",
    "expanded-forms": "7a0956565e7f84b11747eb33931c723f9c387803395540679a3bfe7e099a0452",
    "expanded-support": "e43453ffbb4fb6e782a3c9e0bbfe833458672375274865678be111b656e6aec2",
    "followup-controls": "8277fea0dacf301ab1e708c1e6a3c930ffc619ba44d05fcbafa6df940b6e188b",
}


def parent():
    from safetensors.torch import load_file
    from v37_hard_train import parameter_digest

    validate(PARENT, PINS["sft-only"])
    weights = SOURCE / "adapter/adapter_model.safetensors"
    receipt = read(SOURCE / "report.json")
    tensor = parameter_digest(load_file(weights, device="cpu"))
    require(
        tensor == TENSOR == receipt["rest_adapter_sha256"]
        and receipt["stage"] == "sft"
        and receipt["groups"] == 0
        and receipt["updates"] == 2732
        and receipt["complete"],
        "Wrong SFT boundary",
    )
    return dict(
        study_sha256=PINS["sft-only"],
        training_sha256=file_hash(SOURCE / "SHA256SUMS"),
        training_report_sha256=file_hash(SOURCE / "report.json"),
        adapter_sha256=file_hash(weights),
        adapter_config_sha256=file_hash(SOURCE / "adapter/adapter_config.json"),
        tensor_sha256=tensor,
    )


def design(when):
    for name, expected in PINS.items():
        require(file_hash(V37 / name / "SHA256SUMS") == expected, f"Unrecognized archive {name}")
    plan = read(HARD / "design.json")
    seeds = [7497, 7498, 7499]
    init = "Start at the evaluated, sealed SFT replica. Load its trainable LoRA and reset AdamW and the repeat controller at the RLVR boundary. No supervised updates in this continuation."
    plan["training"]["initialization"] = init
    plan.update(
        registered_utc=when,
        registration_code_sha256=file_hash(Path(__file__)),
        reference_artifact="e6f427838574ff99f619d8ff3908435e4412197c",
        question="How does 706-step RLOO change strict beyond-expanded-symbolic novelty relative to its exact SFT parent?",
        seeds=seeds,
        pair_order=[[ARM] for _ in seeds],
        arms={ARM: dict(adapter=str((TARGET / "adapter").relative_to(ROOT)), training_baseline="v3.7")},
        parent=parent(),
        initialization=init,
        demonstration_examples=0,
        evidence_sha256={**plan["evidence_sha256"], **PINS},
        reuse=dict(
            parent=str(PARENT.relative_to(ROOT)), seeds=seeds, schedule=str(HARD.relative_to(ROOT))
        ),
        analysis_code_sha256={
            n: file_hash(ROOT / "scripts" / n)
            for n in (
                "v37_control_novelty.py",
                "v37_control_forms.py",
                "v37_next_compare.py",
                "v37_sft_replica.py",
                "v37_next_search.py",
            )
        },
        selection="Replay all 706 Hard B RLVR groups in order, matching prompt tokens, retrieval and eight seeds. Use one terminal policy.",
        primary=["strict_outside"],
        secondary=[
            "strict_direct_outside",
            "human inputs reached",
            "typed and repeated draws",
            "strict canonical sensitivity on the 332 complete inputs",
        ],
        analysis="Reuse the three evaluated parent runs. Compare child minus parent per seed and on the mean with 10000 paired input bootstrap resamples (7493). Use pooled vetoes, prior nontriviality and wrapper filters, and subtract both expanded support and all materialized candidates per input. Report cross-seed unions separately. Seeds previously inspected.",
    )
    return plan


def check_design():
    plan = registration(CHILD)
    require(plan == design(plan["registered_utc"]), "Continuation plan or dependency drift")
    return plan


def parent_initializer(load):
    """Use the existing supervised-adapter branch, checking the actual loaded tensors."""

    def checked(args, receipt):
        from peft import get_peft_model_state_dict
        from v37_hard_train import parameter_digest

        require(args.stage == "rl" and args.adapter is None, "Unexpected initialization")
        args.adapter = SOURCE / "adapter"
        model, tokenizer, info = load(args, receipt)
        state = get_peft_model_state_dict(model)
        tensor = parameter_digest(state)
        a, b = ([v for k, v in state.items() if f".lora_{name}." in k] for name in ("A", "B"))
        require(
            tensor == TENSOR
            and len(a) == len(b) == 128
            and len(state) == 256
            and info["trainable_parameters"] == 21233664
            and any(v.count_nonzero().item() for v in b),
            "Loaded policy differs from the exact SFT parent",
        )
        info["initial_adapter"] = dict(sha256=tensor, lora_A=len(a), lora_B=len(b), all_B_zero=False)
        return model, tokenizer, info

    return checked


def check_jobs(jobs, original):
    from v37_hard_train import seed_group

    require(len(jobs) == 706, "Incomplete curriculum")
    for i, ((stage, step, batch), event) in enumerate(zip(jobs, original, strict=True), 1):
        [(row, _, receipt)] = batch
        require(
            stage == event["stage"] == "rl"
            and i == step == event["step"]
            and all(event[k] == v for k, v in receipt.items())
            and event["seeds"] == seed_group(i, row),
            f"Training group {i} differs from Hard B",
        )


def schedule(base, plan):
    import v37_hard_train as t
    import v37_sft_replica

    v37_sft_replica.verify(SOURCE)
    validate(HARD, PINS["hard-residual"])
    curriculum, _, index = t.load_data(HARD)
    tokenizer, stops = t.replay_tokenizer(base)
    groups, _ = t.prepare_inputs(tokenizer, stops, index, curriculum, [])
    jobs = list(t.trajectory(ARM, groups, []))
    orig = HARD / "training/hard-b"
    check_jobs(jobs, (r for r in rows(orig / "training.jsonl.gz") if r["stage"] == "rl"))
    manifest = dict(
        **t.recipe(CHILD, ARM, curriculum),
        parent=plan["parent"],
        continuation_script_sha256=file_hash(Path(__file__)),
    )
    ref = read(orig / "report.json")
    require(
        all(v == ref[k] for k, v in t.recipe(HARD, "hard-b", curriculum).items()), "Hard B recipe drift"
    )
    print("Matched 706 original RLVR groups and 5,648 seeds", flush=True)
    return jobs, manifest, tokenizer, stops


def audit(folder, jobs, manifest, tokenizer, stops):
    """Apply the original event and cost checks with the warm-start identity."""
    import v37_hard_train as t
    from safetensors.torch import load_file

    report = read(folder / "report.json")
    ledger = folder / "training.jsonl"
    weights = folder / "adapter/adapter_model.safetensors"
    require(
        report["complete"]
        and all(report[k] == v for k, v in manifest.items())
        and report["info"]["initial_adapter"]
        == dict(sha256=TENSOR, lora_A=128, lora_B=128, all_B_zero=False)
        and report["rest_adapter_sha256"] is None
        and report["parent"]["tensor_sha256"] == TENSOR
        and file_hash(weights) == report["adapter_sha256"]
        and t.parameter_digest(load_file(weights, device="cpu")) != TENSOR
        and file_hash(folder / "adapter/adapter_config.json") == report["adapter_config_sha256"]
        and payload_hash(ledger) == report["ledger_sha256"],
        "Wrong training receipt, final weights or ledger",
    )
    curve = [dict(stage="start", step=0, wall_s=0.0, sat_calls=0, cuda_s=0.0)]
    total = Counter()
    scale = t.HardOracle().state_dict()["repeat_scale"]
    for expected, event in zip(jobs, rows(ledger), strict=True):
        scale = t.verify_event(event, expected, tokenizer, stops, scale)
        total.update(t.counts(event))
        point = {k: event[k] for k in ("stage", "step", "wall_s", "sat_calls", "cuda_s")}
        require(
            all(point[k] >= curve[-1][k] for k in ("wall_s", "sat_calls", "cuda_s"))
            and point["sat_calls"] == total["sat_calls"],
            "Invalid cost curve",
        )
        curve.append(point)
    require(
        total["updates"] == total["groups"] == 706
        and total["draws"] == 5648
        and total["sat_calls"] > 0
        and all(report[k] == v for k, v in total.items())
        and math.isclose(report["cuda_s"], total["training_cuda_s"] + report["startup_cuda_s"])
        and report["elapsed_wall_s"] >= curve[-1]["wall_s"]
        and report["cuda_s"] >= curve[-1]["cuda_s"],
        "Training totals changed",
    )
    curve.append(
        dict(
            stage="finish",
            step=706,
            wall_s=report["elapsed_wall_s"],
            sat_calls=report["sat_calls"],
            cuda_s=report["cuda_s"],
        )
    )
    return curve


def main():
    import v37_hard_train as t

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "check", "train", "seal", "audit"))
    p.add_argument("--base", type=Path, default=BUILD / "base")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "prepare":
        plan = design(datetime.now(timezone.utc).isoformat())
        CHILD.mkdir()
        write(CHILD / "design.json", plan)
        check_design()
        return
    jobs, manifest, tokenizer, stops = schedule(args.base.resolve(), check_design())
    if args.stage == "check":
        return
    if args.stage == "audit":
        validate(TARGET)
        require(
            audit(TARGET, jobs, manifest, tokenizer, stops) == read(TARGET / "resource-curves.json"),
            "Cost curve mismatch",
        )
        return
    require(not TARGET.exists() and not (CHILD / "SHA256SUMS").exists(), "Training sealed")
    if args.stage == "train":
        with patch.object(t, "initialize_with_receipt", parent_initializer):
            t.train(WORK, args.base.resolve(), manifest, args.resume, jobs, stops)
    with patch.object(t, "audit", audit):
        t.publish(WORK, TARGET, jobs, manifest, tokenizer, stops)
    validate(TARGET)
    print("Sealed", TARGET)


if __name__ == "__main__":
    main()
