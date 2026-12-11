#!/usr/bin/env python3
"""Run and audit the three registered 406-input continuations sequentially on one GPU."""
import argparse
from collections import Counter
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from replicate import ROOT, digest, read

ADAPTERS = {
    "rloo": "72441ebdd86a1587fb0714dc29090f9b6fd5f358b8ff7535fa1d798499cde91f",
    "escape-rloo": "0e67048d14170dd48a4f0c39da3e6a093d50fb0dc08d77d7bcaa3b4ae87ddafe",
}
ARMS = {
    "rloo-discoveries": ("rloo", "discoveries"),
    "rloo-all": ("rloo", "all-sampled"),
    "escape-all": ("escape-rloo", "all-sampled"),
}
FILES = ("allocation.json", "draws.jsonl.gz", "prompt-audit.json", "protocol.json", "summary.json")


def run(script, args, log):
    env = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(ROOT),
        "PYTHONHASHSEED": "7493",
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    with log.open("x") as stream:
        subprocess.run(
            [sys.executable, "-u", str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def seal(folder, target, model, mask, *, expected_counts=None, adapter_sha256=None, correctness_policy=None):
    if expected_counts is None:
        expected_counts = {12: 86, 13: 320}
    if adapter_sha256 is None:
        adapter_sha256 = ADAPTERS[model]
    if correctness_policy is None:
        correctness_policy = "candis-escape" if model == "escape-rloo" else "verified"
    summary = read(folder / "summary.json")
    audit = read(folder / "prompt-audit.json")
    protocol = read(folder / "protocol.json")
    meta = protocol["model_metadata"]
    counts = Counter(r["draws"] for r in read(folder / "allocation.json"))
    if not (
        summary["complete"]
        and summary["complete_dataset"]
        and audit["complete"]
        and protocol["arm"] == audit["arm"] == summary["arm"] == folder.name
        and summary["model_draws"] == audit["neural_draws"] == 5192
        and summary["slots"] == 20768
        and counts == expected_counts
        and protocol["cohort"] == summary["inputs"] == sum(expected_counts.values())
        and summary["draws_sha256"] == audit["draws_sha256"] == digest(folder / "draws.jsonl.gz")
        and meta["adapter_sha256"] == adapter_sha256
        and meta["exclusion"] == mask
        and meta["adapter_algorithm"] == "RLOO"
        and meta["adapter_training_groups"] == meta["adapter_updates"] == 706
        and meta["correctness_policy"] == correctness_policy
        and (mask == "discoveries" or audit["repeated_bodies"] == 0)
    ):
        raise ValueError("Incomplete or mismatched residual search arm")
    checksums = "".join(f"{digest(folder / name)}  {name}\n" for name in sorted(FILES))
    work_manifest = folder / "SHA256SUMS"
    if not work_manifest.exists():
        with work_manifest.open("x") as stream:
            stream.write(checksums)
    if work_manifest.read_text() != checksums:
        raise ValueError("Existing working manifest differs")
    if not target.exists():
        with TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / folder.name
            part.mkdir()
            for name in FILES:
                shutil.copy2(folder / name, part / name)
            (part / "SHA256SUMS").write_text(checksums)
            if any(digest(folder / n) != digest(part / n) for n in FILES):
                raise OSError("Archive did not copy correctly")
            part.rename(target)
    if (target / "SHA256SUMS").read_text() != checksums or any(
        digest(folder / n) != digest(target / n) for n in FILES
    ):
        raise ValueError("Existing archived arm differs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work", type=Path, required=True, help="Working directory with inputs, cpu-screen and full-root"
    )
    cli.add_argument(
        "--evidence", type=Path, required=True, help="Destination directory for sealed arm ledgers"
    )
    cli.add_argument("--base", type=Path, required=True, help="Pinned Qwen3.5-4B base snapshot")
    args = cli.parse_args()
    work, evidence, base = args.work.resolve(), args.evidence.resolve(), args.base.resolve()
    cpu, full = work / "cpu-screen", work / "full-root"
    evidence.mkdir(parents=True, exist_ok=True)
    from frontier_feedback_audit import sealed_schedule
    from full_menu_screen import continue_screen
    from residual_search import load_screen

    screen = continue_screen(load_screen(cpu, sealed_schedule()), full)
    if (
        len(screen.residual) != 406
        or Counter(screen.budgets.values()) != {12: 86, 13: 320}
        or screen.full_root["cost"]["checked_spellings"] != 274
    ):
        raise ValueError("Fresh CPU selection differs from the registered full-menu experiment")
    for arm, (model, mask) in ARMS.items():
        folder = work / arm
        adapter = ROOT / "replication/adapters" / model / "adapter"
        if not (folder / "summary.json").exists():
            run(
                "frontier_model.py",
                [
                    "--work",
                    work / "inputs",
                    "--base",
                    base,
                    "--adapter",
                    adapter,
                    "--residual-screen",
                    cpu,
                    "--full-root",
                    full,
                    "--condition",
                    "frontier",
                    "--exclusion",
                    mask,
                    "--output",
                    folder,
                ],
                work / (arm + ".log"),
            )
        if not (folder / "prompt-audit.json").exists():
            run(
                "residual_feedback_audit.py",
                [
                    "--screen",
                    cpu,
                    "--full-root",
                    full,
                    "--tokenizer",
                    base,
                    "--arm",
                    folder,
                    "--output",
                    folder / "prompt-audit.json",
                ],
                work / (arm + ".audit.log"),
            )
        seal(folder, evidence / arm, model, mask)
        (work / (arm + ".complete")).touch()
        print(f"Sealed {arm}", flush=True)


if __name__ == "__main__":
    main()
