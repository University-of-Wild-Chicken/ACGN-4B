#!/usr/bin/env python3
"""Recreate the recorded example selections for all held-out predicates."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "replication/retrieval"


def materialize(folder, names=None):
    manifest = json.loads((RESOURCES / "manifest.json").read_text())["files"]
    folder.mkdir(parents=True, exist_ok=True)
    for name in (names if names is not None else manifest):
        data = gzip.decompress((RESOURCES / (name + ".gz")).read_bytes())
        if hashlib.sha256(data).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(f"Changed retrieval input {name}")
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Conflicting contents at {path}")
        if not path.exists():
            path.write_bytes(data)


def retrieve(arm, bank, schedule, output, labels):
    args = ["--index", bank, "--schedule", schedule, "--output", output]
    module = "rewrite_retrieval"
    if arm in ("intrinsic", "transfer"):
        module = "yield_rewrite_retrieval" if arm == "intrinsic" else "transfer_rewrite_retrieval"
        name = "pivot-yields" if arm == "intrinsic" else "transfer-yields"
        args.extend(["--yields", labels / (name + ".jsonl"), "--yield-report", labels / (name + ".report.json")])
    subprocess.run([sys.executable, "-m", "rl.equality_explorer." + module, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    materialize(out)
    schedule = out / "heldout.jsonl"
    schedule_data = gzip.decompress((ROOT / "replication/inputs/schedules/heldout.jsonl.gz").read_bytes())
    schedule_lock = json.loads((ROOT / "replication/inputs.json").read_text())["schedules/heldout.jsonl"]
    if hashlib.sha256(schedule_data).hexdigest() != schedule_lock["sha256"]:
        raise ValueError("Held-out schedule differs from input lock")
    schedule.write_bytes(schedule_data)
    expected = json.loads((RESOURCES / "manifest.json").read_text())["selection_sha256"]
    for arm, digest in expected.items():
        path = out / (arm + ".jsonl")
        retrieve(arm, out / "rewrite-bank-v2.jsonl", schedule, path, out)
        rows = list(map(json.loads, path.read_bytes().splitlines()))
        for row in rows:
            for example in row["examples"]:
                # Float summation order can differ across Python hash seeds.
                # The model receives the full selected examples without this score.
                example.pop("retrieval_score")
        encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        actual = hashlib.sha256(encoded).hexdigest()
        if actual != digest:
            raise ValueError(f"{arm} selections differ from the saved run: {actual}")
        print(f"{arm}: matched the recorded selections on {len(path.read_bytes().splitlines())} inputs")


if __name__ == "__main__":
    main()
