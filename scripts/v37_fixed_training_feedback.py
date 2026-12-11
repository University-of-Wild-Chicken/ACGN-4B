#!/usr/bin/env python3
"""Score each archived v3.6 training group on v3.7 with its original completions and reward policy fixed."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from escape_families.cohort import emit_gzip
from multiseed_ledger import NAMES
from v37_audit_native import (
    CLASSES,
    COMMIT,
    NORMALIZER,
    PIPELINE,
    RELEASE,
    ROOT,
    SEMANTIC,
    check_or_write,
)
from v37_training_audit import STUDY, TRANSFER, freeze

ARCHIVES = {
    "rloo-all": ROOT / "evidence/v3.6/frontier/symmetric/training",
    "escape-all": ROOT / "evidence/v3.6/escape-training/training",
}
PARTS = (
    "syntax_reward",
    "correctness_reward",
    "novelty_reward",
    "repeat_reward",
    "untyped_reward",
)


def digest(value):
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def score(v):
    proof, reward = v["verification"], v["training_reward"]
    return dict(
        typed=proof["typed"],
        accepted=proof["accepted"],
        canonical_equal=proof["canonical_equal"],
        outside_candis=reward["novelty_eligible"],
        components=[reward[k] for k in PARTS],
        total=v["reward"],
    )


def record_fixed(src, oracle, policy, schedule):
    from scripts.symmetric_rlvr import score_group

    for old, row in zip(rows(src / "training.jsonl.gz"), schedule, strict=True):
        require(
            old["input_key"] == row["input_key"]
            and old["seed"] == row["sampling_seed"],
            "Draw schedule changed",
        )
        completions = [s["candidate"] for s in old["scores"]]
        checked, controller = score_group(oracle, row, completions, policy)
        for d in checked:
            v = d["verification"]
            require(
                v.get("pipeline", PIPELINE) == PIPELINE
                and (
                    not v["accepted"]
                    or v.get("pipeline") == PIPELINE
                    or v.get("canonical_status") == "CANONICAL_ERROR"
                ),
                "Different release decision",
            )
        yield dict(
            step=old["step"],
            input_key=row["input_key"],
            inputs_sha256=digest(completions),
            controller=controller,
            scores=[score(v) for v in checked],
        )


def compare(arm, raw, original, schedule):
    from scripts.symmetric_rlvr import rloo

    total = Counter()
    components = Counter()
    by_origin = {}
    accepted = Counter()
    evidence = []
    for old, new, subject in zip(
        rows(original / "training.jsonl.gz"), rows(raw), schedule, strict=True
    ):
        step = old["step"]
        require(
            new["step"] == step
            and new["input_key"] == old["input_key"] == subject["input_key"]
            and new["inputs_sha256"] == digest([s["candidate"] for s in old["scores"]]),
            "Misaligned replay",
        )
        old_scores = [score(s) for s in old["scores"]]
        new_scores = new["scores"]
        require(
            len(new_scores) == len(old_scores) == 8
            and [s["total"] for s in old_scores] == old["rewards"],
            "Wrong number of proposals or stored rewards",
        )
        old_a = rloo(old["rewards"])
        new_a = rloo([s["total"] for s in new_scores])
        require(old_a == old["advantages"], "Unexpected archived advantages")
        rew = []
        adv = []
        recognition = []
        group_components = Counter()
        for idx, (a, b) in enumerate(zip(old_scores, new_scores, strict=True)):
            if a["total"] != b["total"]:
                rew.append(idx)
            if old_a[idx] != new_a[idx]:
                adv.append(idx)
            if (
                a["accepted"]
                and b["accepted"]
                and a["outside_candis"] != b["outside_candis"]
            ):
                recognition.append(idx)
            accepted.update(
                typed_decision_changes=int(a["typed"] != b["typed"]),
                acceptance_changes=int(a["accepted"] != b["accepted"]),
            )
            for field, x, y in zip(
                PARTS, a["components"], b["components"], strict=True
            ):
                group_components[field] += int(x != y)
        if rew or adv or recognition:
            evidence.append(
                dict(
                    step=step,
                    input_key=old["input_key"],
                    origin=subject["origin"],
                    reward_draws=rew,
                    advantage_draws=adv,
                    membership_draws=recognition,
                    changed_components=dict(group_components),
                )
            )
        counts = dict(
            groups=1,
            draws=8,
            changed_rewards=len(rew),
            changed_advantages=len(adv),
            affected_reward_groups=int(bool(rew)),
            changed_accepted_escape_memberships=len(recognition),
            changed_controllers=int(old["controller"] != new["controller"]),
        )
        total.update(counts)
        by_origin.setdefault(subject["origin"], Counter()).update(counts)
        components.update(group_components)
    require(
        total["groups"] == 706 and total["draws"] == 5648,
        "Incomplete fixed-completion replay",
    )
    return dict(
        arm=arm,
        all={**total, **accepted},
        by_origin=by_origin,
        changed_components=components,
        affected_groups=evidence,
        native_replay_sha256=file_hash(raw),
        v36_report_sha256=file_hash(original / "report.json"),
    )


if __name__ == "__main__":
    from scripts import replicate
    from rl.equality_explorer.qlora_oracle import TrainingOracle

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    cli.add_argument(
        "--work", type=Path, default=ROOT / "build/v3.7-trained/audit/input"
    )
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    design, _ = freeze(args.study)
    replicate.prepare(args.work)
    schedule = list(rows(args.work / "schedules/train.jsonl"))
    out = args.study / "training-audit/fixed-v36"
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    files = ["summary.json"]
    for arm in NAMES:
        original = ARCHIVES[arm]
        tr = read(original / "report.json")
        meta = read(TRANSFER / f"seed-7494/{arm}/protocol.json")["model_metadata"]
        require(
            file_hash(original / "report.json") == meta["adapter_report_sha256"]
            and tr["adapter_sha256"] == meta["adapter_sha256"]
            and tr["ordered_inputs_sha256"]
            == design["training"]["ordered_input_keys_sha256"]
            and sha256(
                gzip.decompress((original / "training.jsonl.gz").read_bytes())
            ).hexdigest()
            == tr["ledger_sha256"],
            "Archived policy, training schedule or trajectory mismatch",
        )
        path = out / f"{arm}.jsonl.gz"
        if args.native:
            with TrainingOracle(
                args.work / "cohort", CLASSES, RELEASE, NORMALIZER, SEMANTIC
            ) as oracle:
                tmp = path.with_suffix(".partial")
                emit_gzip(
                    tmp, record_fixed(original, oracle, design["arms"][arm], schedule)
                )
                tmp.replace(path)
        result[arm] = compare(arm, path, original, schedule)
        files.append(path.name)
    result = dict(
        acgn_commit=COMMIT,
        pipeline=PIPELINE,
        components=PARTS,
        interpretation="Each arm replays its own archived 706 groups with original declarations, completion order, syntax, SAT/Rewarder, novelty, adaptive repeat history and RLOO credit computed under v3.7. No model optimization or generation occurs.",
        arms=result,
    )
    if args.native:
        write(out / "summary.json", result)
    else:
        require(
            read(out / "summary.json") == json.loads(json.dumps(result)),
            "Fixed-trajectory replay statistics changed",
        )
    check_or_write(out, files, args.native)
    print({a: r["all"] for a, r in result["arms"].items()})
