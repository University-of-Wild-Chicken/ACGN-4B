#!/usr/bin/env python3
"""Verify an archived 706-update RLVR trajectory, optionally materializing it for bank construction."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(arm, output=None):
    folder = ROOT / "evidence/training"
    report = json.loads((folder / (arm + ".json")).read_bytes())
    data = gzip.decompress((folder / (arm + ".jsonl.gz")).read_bytes())
    if not report["complete"] or sha256(data).hexdigest() != report["ledger_sha256"]:
        raise ValueError("Historical training trajectory differs from its receipt")
    raw = gzip.decompress((ROOT / "replication/inputs/schedules/train.jsonl.gz").read_bytes())
    lock = json.loads((ROOT / "replication/inputs.json").read_bytes())
    if sha256(raw).hexdigest() != lock["schedules/train.jsonl"]["sha256"]:
        raise ValueError("Training schedule digest mismatch")
    steps, schedule = data.splitlines(), raw.splitlines()
    if len(steps) != len(schedule) or len(steps) != report["updates"] or len(steps) != 706:
        raise ValueError("Historical update count mismatch")
    typed = novel = draws = 0
    for ordinal, (step, target) in enumerate(zip(map(json.loads, steps), map(json.loads, schedule)), 1):
        if (step["id"], step["input_key"], step["seed"], step["step"]) != (
                target["id"], target["input_key"], target["sampling_seed"], ordinal):
            raise ValueError(f"Historical row differs from the frozen schedule at update {ordinal}")
        scores = step["scores"]
        if len(scores) != 8 or step["rewards"] != [s["reward"] for s in scores]:
            raise ValueError(f"Invalid eight-draw group at update {ordinal}")
        typed += sum(s["verification"]["typed"] for s in scores)
        novel += sum(s["training_reward"]["novelty_reward"] > 0 for s in scores)
        draws += len(scores)
    if (typed, novel, draws) != (report["typed"], report["discoveries"], report["draws"]):
        raise ValueError("Trajectory totals disagree with its stage report")
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for name, contents in (("training.jsonl", data), ("report.json", json.dumps(report, indent=2).encode()+b"\n")):
            path = output / name
            if path.exists() and path.read_bytes() != contents:
                raise ValueError(f"Conflicting archived trajectory at {path}")
            if not path.exists():
                path.write_bytes(contents)
    return dict(arm=arm, updates=len(steps), draws=draws, typed=typed, novelty_rewards=novel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("direct706", "sft706"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(json.dumps(load(args.arm, args.output)))
