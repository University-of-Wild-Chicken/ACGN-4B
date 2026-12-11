#!/usr/bin/env python3
"""Bind both v3.7 training outputs to the prior schedule and document actual trajectory agreement."""
import argparse
import gzip
import json
from pathlib import Path

from replicate import ROOT, digest, read


OLD = ROOT / "evidence/v3.6"
DEFAULT = ROOT / "evidence/v3.7/trained-multiseed"
HISTORICAL = {
    "rloo-all": OLD / "frontier/symmetric/training",
    "escape-all": OLD / "escape-training/training",
}
DESIGN = "314bdbf2a04247068ad478f4568767eac97ebf18d6ecaf3f82831773f7179f6c"


def require(check, message):
    if not check:
        raise ValueError(message)


def read_groups(folder):
    with gzip.open(folder / "training.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def trajectory(left, right):
    matches = {
        field: []
        for field in ("tokens", "rewards", "advantages", "loss", "gradient_norm")
    }
    token_draws = reward_draws = 0
    for step, (a, b) in enumerate(zip(left, right, strict=True), 1):
        for key in ("step", "id", "input_key", "seed"):
            require(a[key] == b[key], f"Different {key} at group {step}")
        require(
            a["step"] == step and all(len(c["token_ids"]) == 8 for c in (a, b)),
            "Invalid matched group",
        )
        for label, key in (
            ("tokens", "token_ids"),
            ("rewards", "rewards"),
            ("advantages", "advantages"),
            ("loss", "loss"),
            ("gradient_norm", "gradient_norm"),
        ):
            matches[label].append(a[key] == b[key])
        token_draws += sum(
            x == y for x, y in zip(a["token_ids"], b["token_ids"], strict=True)
        )
        reward_draws += sum(
            x == y for x, y in zip(a["rewards"], b["rewards"], strict=True)
        )
    return {
        "first_different_group": {
            name: next((i for i, matched in enumerate(flags, 1) if not matched), None)
            for name, flags in matches.items()
        },
        "identical_groups": {key: sum(flags) for key, flags in matches.items()},
        "identical_sampled_token_sequences_at_same_input_and_draw": token_draws,
        "identical_reward_at_same_input_and_draw": reward_draws,
        "first_group": {
            key: dict(left=left[0][key], right=right[0][key])
            for key in ("gradient_norm", "loss", "kl_sum")
        },
    }


def checkpoint_info(study):
    registration_path = study / "training/registration.json"
    registration = read(registration_path)
    require(
        registration["design_sha256"] == DESIGN == digest(study / "design.json"),
        "Changed registration",
    )
    old_comparisons, groups, arms, initials = {}, {}, {}, []
    for arm, previous_folder in HISTORICAL.items():
        out = study / "training" / arm
        report = read(out / "report.json")
        with (out / "SHA256SUMS").open() as stream:
            manifest = {
                f.strip(): h for h, f in (line.split(None, 1) for line in stream)
            }
        require(
            set(manifest)
            == {
                "report.json",
                "training.jsonl.gz",
                "adapter/adapter_model.safetensors",
                "adapter/adapter_config.json",
            }
            and all(digest(out / f) == h for f, h in manifest.items()),
            "Broken training archive",
        )
        groups[arm] = gs = read_groups(out)
        initial = report["info"]["initial_adapter"]
        require(
            report["complete"]
            and report["groups"] == len(gs) == 706
            and report["updates"] == 706
            and report["draws"] == 5648,
            "Incomplete training run",
        )
        require(
            initial["all_B_zero"]
            and initial["lora_A"] == initial["lora_B"] > 0
            and gs[0]["kl_sum"] == 0
            and gs[0]["seed"] == registration["first_sampling_seed"],
            "Untuned starting-point evidence differs",
        )
        require(
            report["base_receipt_sha256"] == registration["base_receipt_sha256"]
            and report["settings"]["acgn_commit"] == registration["acgn_commit"]
            and report["settings"]["driver_sha256"]
            == registration["direct_training_code_sha256"]["scripts/v37_train.py"]
            and report["trainer_sha256"]
            == registration["direct_training_code_sha256"]["scripts/symmetric_rlvr.py"]
            and report["settings"]["correctness_policy"]
            == registration["reward_policy"][arm]
            and report["ordered_inputs_sha256"]
            == registration["ordered_inputs_sha256"],
            "Training identity changed",
        )
        initials.append(initial)
        previous = read_groups(previous_folder)
        require(
            len(previous) == len(gs)
            and report["adapter_sha256"]
            != read(previous_folder / "report.json")["adapter_sha256"],
            "Previously trained adapter or incomplete prior trajectory",
        )
        old_comparisons[arm] = trajectory(previous, gs)
        old_comparisons[arm]["old_report_sha256"] = digest(
            previous_folder / "report.json"
        )
        old_comparisons[arm]["old_ledger_sha256"] = digest(
            previous_folder / "training.jsonl.gz"
        )
        arms[arm] = {
            "report_sha256": manifest["report.json"],
            "compressed_ledger_sha256": manifest["training.jsonl.gz"],
            "adapter_sha256": report["adapter_sha256"],
            "adapter_config_sha256": report["adapter_config_sha256"],
            "manifest_sha256": digest(out / "SHA256SUMS"),
            "initial_adapter": initial,
            "base_revision": report["base_revision"],
            "base_receipt_sha256": report["base_receipt_sha256"],
            "groups": report["groups"],
            "nonzero_gradient_updates": report["updates"],
            "first_group_kl": gs[0]["kl_sum"],
            "typed_training_draws": report["typed"],
            "typed_training_repeats": report["typed_repeats"],
            "scope3_novel_discoveries": report["discoveries"],
            "strict_accepted_draws": report["verified"],
            "outside_candis_correctness_positive_draws": sum(
                draw["training_reward"]["correctness_reward"] > 0
                and draw["training_reward"]["novelty_eligible"]
                for g in gs
                for draw in g["scores"]
            ),
            "actual_positive_correctness_draws": sum(
                draw["training_reward"]["correctness_reward"] > 0
                for g in gs
                for draw in g["scores"]
            ),
        }
    pair = trajectory(groups["rloo-all"], groups["escape-all"])
    require(
        initials[0] == initials[1]
        and groups["rloo-all"][0]["token_ids"] == groups["escape-all"][0]["token_ids"],
        "Different adapter initialization or first sampled group",
    )
    return {
        "acgn_commit": registration["acgn_commit"],
        "design_sha256": DESIGN,
        "registration_sha256": digest(registration_path),
        "arms": arms,
        "between_reward_policies_left_standard_right_escape": pair,
        "cross_release_same_policy_left_v36_right_v37": old_comparisons,
        "interpretation": "The historical comparison fixes model snapshot, training inputs, seeds and optimizer settings. Matching sampled-token or reward fields need not imply matching gradient tensors. Counts compare the same chronological training group and decode slot on each trajectory.",
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=DEFAULT)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    result = checkpoint_info(args.study)
    dest = args.study / "training/checkpoints.json"
    if args.write:
        body = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        with dest.open("x") as f:
            f.write(body)
    else:
        require(
            read(dest) == result, "Reconstructed training checkpoint receipt differs"
        )
    print(
        "Verified two 706-update v3.7 adapters and their shared untuned initial state"
    )
