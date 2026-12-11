#!/usr/bin/env python3
"""Verify the independent initialization, v3.7 rewards, 706 matched groups, and final policy files."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from multiseed_ledger import NAMES, manifest
from v37_audit_native import (
    BUILD,
    CLASSES,
    COMMIT,
    INPUTS,
    NORMALIZER,
    PIPELINE,
    RELEASE,
    ROOT,
    SEMANTIC,
)
from v37_audit_native import STUDY as TRANSFER

STUDY = ROOT / "evidence/v3.7/trained-multiseed"
DESIGN = "314bdbf2a04247068ad478f4568767eac97ebf18d6ecaf3f82831773f7179f6c"
TRAINING_DESIGN = "5ed52ef176cd657ccda0a043d86f67dfa1981f309c79ae47883de15da856fb7f"
TRAIN_FILES = {
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "training.jsonl.gz",
    "report.json",
}


def freeze(root):
    require(
        file_hash(root / "design.json") == DESIGN
        and file_hash(root / "training/registration.json") == TRAINING_DESIGN,
        "Different registration",
    )
    design = read(root / "design.json")
    train = read(root / "training/registration.json")
    require(
        train["design_sha256"] == DESIGN
        and design["release"]["commit"] == train["acgn_commit"] == COMMIT
        and design["pipeline"] == train["pipeline"] == PIPELINE,
        "Incorrect release",
    )
    require(
        all(file_hash(TRANSFER / p) == h for p, h in design["baseline_sha256"].items()),
        "Changed comparison baseline",
    )
    require(
        all(
            file_hash(ROOT / p) == h
            for p, h in train["direct_training_code_sha256"].items()
        ),
        "Changed training implementation",
    )
    return design, train


def check_training(root, arm, work, native):
    # The generic component auditor independently rechecks the chronological oracle state and native SAT proofs.
    from audit_escape_training import run as replay_rewards
    from scripts import replicate
    from unittest.mock import patch

    RECEIPT = replicate.RECEIPT
    from rl.equality_explorer.verifier_build import verify_build

    design, train = freeze(root)
    weights = root / "training" / arm
    receipt = read(weights / "report.json")
    files = manifest(weights, TRAIN_FILES)
    setting = receipt["settings"]
    require(
        files["adapter/adapter_model.safetensors"] == receipt["adapter_sha256"]
        and files["adapter/adapter_config.json"] == receipt["adapter_config_sha256"]
        and setting["acgn_commit"] == COMMIT
        and setting["verifier_pipeline"] == PIPELINE
        and setting["driver_sha256"]
        == train["direct_training_code_sha256"]["scripts/v37_train.py"]
        and receipt["trainer_sha256"]
        == train["direct_training_code_sha256"]["scripts/symmetric_rlvr.py"]
        and setting["verifier_build_sha256"]
        == train["native_verifier_build_sha256"]
        == file_hash(BUILD / "verifier/build.json")
        and receipt["ordered_inputs_sha256"]
        == train["ordered_inputs_sha256"]
        == design["training"]["ordered_input_keys_sha256"],
        "Wrong training provenance",
    )
    require(
        setting["correctness_policy"]
        == train["reward_policy"][arm]
        == design["arms"][arm]
        and train["settings"] == design["training"]["settings"]
        and all(setting[k] == v for k, v in train["settings"].items())
        and receipt["base_revision"] == read(RECEIPT)["revision"] == setting["revision"]
        and receipt["base_receipt_sha256"]
        == train["base_receipt_sha256"]
        == file_hash(RECEIPT),
        "Wrong base model or optimizer settings",
    )
    require(
        receipt["complete"]
        and receipt["groups"] == receipt["updates"] == 706
        and receipt["draws"] == 5648
        and receipt["algorithm"] == "RLOO"
        and receipt["reference"] == "untuned frozen NF4 base, adapter disabled",
        "Fresh initialization or update count differs",
    )
    initial = receipt["info"]["initial_adapter"]
    require(
        initial["all_B_zero"]
        and initial["lora_A"]
        == initial["lora_B"]
        == len(receipt["info"]["adapter_target_names"])
        and initial["lora_A"] > 0
        and len(bytes.fromhex(initial["sha256"])) == 32,
        "Initial adapter contribution is not proven zero",
    )
    schedule = list(rows(INPUTS / "schedules/train.jsonl"))
    origins = Counter(r["origin"] for r in schedule)
    require(
        origins == design["training"]["training_origins"]
        and len({r["input_key"] for r in schedule}) == len(schedule) == 706,
        "Training input population changed",
    )
    verify_build(CLASSES, NORMALIZER, RELEASE)
    # The published v3.6 reward auditor reads these four module attributes. Bind them only
    # for this replay so its historical measured source and default behavior stay intact.
    with patch.multiple(
        replicate,
        CLASSES=CLASSES,
        RELEASE=RELEASE,
        NORMALIZER=NORMALIZER,
        SEMANTIC=SEMANTIC,
    ):
        replay = replay_rewards(weights, work, native=native)
    require(
        replay["source_schedule_sha256"]
        == train["archive_input_sha256"]["schedules/train.jsonl"]
        == design["training"]["training_schedule_sha256"],
        "Training schedule changed",
    )
    first = None
    statuses = Counter()
    kls = []
    tokens = []
    for row in rows(weights / "training.jsonl.gz"):
        total = sum(map(len, row["token_ids"]))
        require(
            total > 0
            and len(row["stopped"]) == len(row["replayed_logprob_sums"]) == 8
            and math.isclose(row["kl_per_token"] * total, row["kl_sum"], abs_tol=1e-9)
            and row["kl_per_token"] > -1e-6
            and math.isfinite(row["loss"])
            and row["gradient_norm"] > 0
            and math.isfinite(row["gradient_norm"]),
            "Invalid policy update",
        )
        kls.append(row["kl_sum"])
        tokens.append(total)
        if first is None:
            require(
                row["step"] == 1
                and row["seed"] == train["first_sampling_seed"]
                and row["kl_sum"] == 0,
                "Nonzero divergence from the untuned base before the first update",
            )
            draws = json.dumps(row["token_ids"], separators=(",", ":"))
            first = {
                "seed": row["seed"],
                "sampled_token_ids_sha256": sha256(draws.encode()).hexdigest(),
                "kl_sum": row["kl_sum"],
            }
        for item in row["scores"]:
            v = item["verification"]
            statuses[v["status"]] += 1
            if "pipeline" in v:
                require(v["pipeline"] == PIPELINE, "Mixed native training releases")
            if v["accepted"]:
                require(
                    v["scope"] == v["bitwidth"] == v["maxseq"] == 3
                    and (
                        v.get("pipeline") == PIPELINE
                        or v.get("canonical_status") == "CANONICAL_ERROR"
                    ),
                    "Unbound training positive",
                )
    require(sum(tokens) == receipt["tokens"], "Token recount differs")
    summary = dict(
        arm=arm,
        report_sha256=files["report.json"],
        training_registration_sha256=TRAINING_DESIGN,
        base_revision=receipt["base_revision"],
        initial=initial,
        first_group=first,
        native_statuses=statuses,
        token_weighted_kl=math.fsum(kls) / sum(tokens),
        trained_tokens=sum(tokens),
        **replay,
    )
    out = root / "training-audit"
    path = out / f"{arm}.json"
    if native:
        out.mkdir(exist_ok=True)
        write(path, summary)
    else:
        require(
            read(path) == {**summary, "native_replayed": True},
            "Native and offline training recount differ",
        )
    return summary


def qualify_pair(root):
    audits = {arm: read(root / f"training-audit/{arm}.json") for arm in NAMES}
    a, b = audits.values()
    require(
        a["initial"] == b["initial"]
        and a["first_group"] == b["first_group"]
        and a["ordered_inputs_sha256"] == b["ordered_inputs_sha256"]
        and a["base_revision"] == b["base_revision"]
        and all(x["native_replayed"] for x in audits.values()),
        "The new policies lack a shared untuned initial state",
    )
    for arm, x in audits.items():
        report = read(root / f"training/{arm}/report.json")
        require(
            x["report_sha256"] == file_hash(root / f"training/{arm}/report.json")
            and x["adapter_sha256"] == report["adapter_sha256"]
            and x["ledger_sha256"] == report["ledger_sha256"],
            "Trained policy was not qualified",
        )
    return audits


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument(
        "--work", type=Path, default=ROOT / "build/v3.7-trained/audit/input"
    )
    cli.add_argument("--arm", choices=NAMES)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    for name in (args.arm,) if args.arm else NAMES:
        result = check_training(args.study, name, args.work, args.native)
        print(name, result["by_origin"]["all"], result["first_group"], flush=True)
    if not args.arm:
        qualify_pair(args.study)
