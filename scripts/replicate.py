#!/usr/bin/env python3
"""Prepare the frozen cohort and run the Qwen four-arm experiment."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "replication"
INPUTS = BUNDLE / "inputs.json"
RECEIPT = BUNDLE / "qwen3.5-4b.json"
RELEASE = ROOT / ".deps/acgn-v3.6"
CLASSES = ROOT / "build/verifier/classes"
SEMANTIC = ROOT / "build/semantic/classes"
NORMALIZER = ROOT / "build/normalizer"
ARMS = ("untuned", "direct", "sft_rlvr", "uniform")
SEED = 7493
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def jsonl(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def prepare(work):
    for key, item in read(INPUTS).items():
        dest = work / key
        if dest.exists():
            if digest(dest) != item["sha256"]:
                raise ValueError(f"Prepared file has changed: {dest}")
            continue
        compressed = BUNDLE / "inputs" / (key + ".gz")
        raw = gzip.decompress(compressed.read_bytes())
        if len(raw) != item["bytes"] or sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(f"Invalid input bundle member: {key}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
            handle.write(raw)
        try:
            # Publish the entire file atomically; preserve any concurrent writer.
            os.link(handle.name, dest)
        except FileExistsError:
            if digest(dest) != item["sha256"]:
                raise
        finally:
            os.unlink(handle.name)
    print(f"Verified {len(read(INPUTS))} input files under {work}", flush=True)


def validate_model(base, download):
    receipt = read(RECEIPT)
    if download:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=receipt["repository"], revision=receipt["revision"],
                          local_dir=base, allow_patterns=[f["path"] for f in receipt["files"]])
    for entry in receipt["files"]:
        path = base / entry["path"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Incorrect model snapshot file: {path}")
    print(f'Verified {receipt["repository"]} at {receipt["revision"]}', flush=True)


def audit(work):
    from rl.equality_explorer.qlora_oracle import (heldout_records, input_key, sft_rows, training_records,
                                                   verify_build)
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    from rl.equality_explorer.train import stable_seed

    verify_build(CLASSES, NORMALIZER, RELEASE)
    cohort = work / "cohort"
    data = cohort / "dataset/examples.jsonl"
    train = training_records(cohort, 706)
    test = heldout_records(data, 649)
    keys = {r["input_key"] for r in train}
    if keys & {r["input_key"] for r in test} or len(keys) != 706:
        raise ValueError("Training and held-out inputs overlap or repeat")
    for name, records in (("train", train), ("heldout", test)):
        expected = list(jsonl(work / f"schedules/{name}.jsonl"))
        for i, (row, frozen) in enumerate(zip(records, expected, strict=True), 1):
            parts = ("qlora-rlvr", i, row["id"]) if name == "train" else ("qlora-heldout", row["id"])
            if frozen != {**row, "sampling_seed": stable_seed(SEED, *parts)}:
                raise ValueError(f"The frozen {name} schedule differs at {i}")
    sft = sft_rows(data, 1024)
    if len({r["input_key"] for r in sft}) != 1024:
        raise ValueError("Incomplete SFT cohort")
    # Verify the blind trainer's digest-only teacher exclusion file against the
    # newly built normalizer. Teacher text stays in this offline audit process.
    refs = {r["input_key"]: r for r in jsonl(cohort / "blind/selected-reward-exclusions.jsonl")}
    teachers = defaultdict(set)
    with RewriteNormalizer(NORMALIZER, RELEASE) as normalizer:
        for row in jsonl(data):
            if row["split"] != "train":
                continue
            key = input_key(row)
            if key not in keys:
                continue
            src = normalizer.normalize(row["context"], row["source"])
            dst = normalizer.normalize(row["context"], row["target"])
            if (src.get("unresolved_obligations") or dst.get("unresolved_obligations")
                    or src["ast_sha256"] != refs[key]["source_ast_sha256"]
                    or src["normalized_sha256"] != refs[key]["normalized_source_sha256"]):
                raise ValueError(f"Source or teacher identity changed for {row['id']}")
            teachers[key].add(dst["normalized_sha256"])
    if keys != set(refs) or any(set(refs[k]["normalized_teacher_sha256"]) != teachers[k] for k in keys):
        raise ValueError("The freshly built normalizer disagrees with the blind exclusion set")
    print("Verified 706 RLVR and 649 held-out inputs, 1,024 SFT inputs, per-draw seeds, and blind keys.")


def check_recipe(work, small):
    # A one-update SFT parent has the same architecture as the 256-update parent.
    # Bind staged commands to one protocol so a smoke adapter cannot enter a full run.
    path = work / "recipe.json"
    recipe = {"format": 1, "seed": SEED, "sft_steps": 1 if small else 256,
              "rlvr_steps": 1 if small else 706, "heldout_inputs": 1 if small else 649,
              "draws_per_input": 8, "input_manifest_sha256": digest(INPUTS),
              "base_receipt_sha256": digest(RECEIPT),
              "acgn_commit": read(ROOT / "deps/acgn.json")["commit"]}
    if path.exists():
        if read(path) != recipe:
            raise ValueError(f"Recipe differs from this work directory: {path}")
    else:
        with path.open("x") as stream:
            json.dump(recipe, stream, indent=2)
            stream.write("\n")


def run_module(module, arguments):
    cmd = [sys.executable, "-m", f"rl.equality_explorer.{module}", *map(str, arguments)]
    env = dict(os.environ, PYTHONHASHSEED=str(SEED), TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def train_or_generate(stage, work, base, arm, small):
    if stage == "generate" and arm == "uniform":
        raise ValueError("Uniform proposals are generated by the score stage")
    data = work / "cohort/dataset/examples.jsonl"
    common = ["--base", base, "--base-receipt", RECEIPT, "--revision", read(RECEIPT)["revision"],
              "--seed", SEED, "--temperature", 0.8, "--max-length", 2048, "--max-new-tokens", 96,
              "--samples", 8, "--rank", 16]
    if stage == "sft":
        args = ["sft", "--output", work / "training/sft", "--data", data,
                "--steps", 1 if small else 256, "--batch", 4, "--microbatch", 2, "--lr", 1e-4]
    elif stage == "generate":
        args = ["evaluate", "--data", data, "--steps", 1 if small else 649, "--output", work / "generated" / arm]
        if arm != "untuned":
            args += ["--adapter", work / "training" / arm / "adapter"]
    else:
        args = ["rl", "--output", work / "training" / stage, "--cohort", work / "cohort",
                "--normalizer", NORMALIZER, "--semantic-classes", SEMANTIC, "--classes", CLASSES,
                "--release", RELEASE, "--steps", 1 if small else 706, "--lr", 1e-6, "--microbatch", 1]
        args += ["--from-base"] if stage == "direct" else ["--adapter", work / "training/sft/adapter"]
    run_module("qlora_train", [*args, *common])


def score(work, arm, small):
    from rl.equality_explorer.qlora_oracle import evaluate_heldout, heldout_records, uniform_group
    limit = 1 if small else 649
    data = work / "cohort/dataset/examples.jsonl"
    records = heldout_records(data, limit, SEED)
    schedule = list(jsonl(work / "schedules/heldout.jsonl"))[:limit]
    if arm == "uniform":
        groups = (uniform_group(row, SEED) for row in records)
    else:
        directory = work / "generated" / arm
        report = read(directory / "report.json")
        ledger = directory / "candidates.jsonl"
        if (not report["complete"] or report["inputs"] != limit or report["draws"] != limit*8
                or report["ledger_sha256"] != digest(ledger)
                or report["base_receipt_sha256"] != digest(RECEIPT)
                or report["dataset_sha256"] != digest(data)):
            raise ValueError(f"Unbound or incomplete {arm} generation")
        expected_parent = None if arm == "untuned" else digest(work / "training" / arm / "adapter/adapter_model.safetensors")
        if report.get("parent_adapter_sha256") != expected_parent:
            raise ValueError(f"Incorrect parent for {arm} generation")
        groups = []
        for ref, generated in zip(schedule, jsonl(ledger), strict=True):
            if ((ref["id"], ref["input_key"], ref["sampling_seed"]) !=
                    (generated["id"], generated["input_key"], generated["seed"])):
                raise ValueError(f"Incorrect held-out schedule for {arm}")
            groups.append(generated["candidates"])
    summary = evaluate_heldout(data, CLASSES, RELEASE, NORMALIZER, records, groups,
                               work / "scored" / arm, arm, SEED, SEMANTIC)
    print(json.dumps(summary, indent=2))


def compare(work, small):
    limit = 1 if small else 649
    results = {}
    cohort_ids = set()
    for arm in ARMS:
        folder = work / "scored" / arm
        report = read(folder / "summary.json")
        if (report["arm"] != arm or not report["complete"] or report["draws"] != limit*8
                or report["inputs"] != limit or report["draws_sha256"] != digest(folder / "draws.jsonl")
                or report["discoveries_sha256"] != digest(folder / "discoveries.jsonl")
                or report["acgn_commit"] != read(ROOT / "deps/acgn.json")["commit"]
                or report["verifier_build_sha256"] != digest(CLASSES.parent / "build.json")):
            raise ValueError(f"Invalid or unbound scoring result for {arm}")
        cohort_ids.add(report["cohort_sha256"])
        results[arm] = {k: report[k] for k in ("draws","typed","typed_repeats","typed_repeat_rate",
                                               "discoveries","discovery_inputs")}
    if len(cohort_ids) != 1:
        raise ValueError("Held-out cohorts differ")
    output = {"acgn_commit": read(ROOT / "deps/acgn.json")["commit"],
              "inputs": limit, "seed": SEED, "cohort_sha256": cohort_ids.pop(),
              "normalizer_sha256": digest(NORMALIZER / "build.json"), "arms": results}
    text = json.dumps(output, indent=2) + "\n"
    (work / "comparison.json").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","model","audit","sft","direct","sft_rlvr","generate","score","compare","all"))
    parser.add_argument("--work", type=Path, required=True, help="output directory on storage you control")
    parser.add_argument("--base", type=Path, help="local Qwen snapshot (default: WORK/base)")
    parser.add_argument("--download", action="store_true", help="acquire exact model revision during model stage")
    parser.add_argument("--arm", choices=ARMS, help="arm for generate or score")
    parser.add_argument("--smoke", action="store_true", help="one update and one held-out input per arm")
    args = parser.parse_args()
    if bool(args.arm) != (args.stage in ("score","generate")):
        parser.error("Specify --arm for generate or score only")
    if args.download and args.stage != "model":
        parser.error("--download is available in the model stage")
    work = args.work.resolve()
    base = args.base.resolve() if args.base else work / "base"
    if args.stage == "model":
        validate_model(base, args.download)
        return
    prepare(work)
    if args.stage not in ("prepare", "audit"):
        check_recipe(work, args.smoke)
    if args.stage in ("audit", "all"):
        audit(work)
    if args.stage == "all":
        for stage in ("sft", "direct", "sft_rlvr"):
            train_or_generate(stage, work, base, None, args.smoke)
        for arm in ARMS:
            if arm != "uniform":
                train_or_generate("generate", work, base, arm, args.smoke)
            score(work, arm, args.smoke)
        compare(work, args.smoke)
    elif args.stage in ("sft", "direct", "sft_rlvr", "generate"):
        train_or_generate(args.stage, work, base, args.arm, args.smoke)
    elif args.stage == "score":
        score(work, args.arm, args.smoke)
    elif args.stage == "compare":
        compare(work, args.smoke)


if __name__ == "__main__":
    main()
