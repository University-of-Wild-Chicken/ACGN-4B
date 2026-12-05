"""Prepare source-only inputs and a separate teacher hash registry for the mined-input trainer."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from .data import alpha_key
from .train import file_hash


def project(data, normalized_train, output):
    catalog_report = json.loads(normalized_train.with_name("train-report.json").read_text())
    if (catalog_report["complete"] is not True or catalog_report["split"] != "train"
            or file_hash(normalized_train) != catalog_report["catalog_sha256"]
            or file_hash(data) != catalog_report["data_sha256"]):
        raise ValueError("Training data or normalized teacher catalog changed")
    inputs = {}
    teachers = defaultdict(set)
    source_hashes = {}
    with data.open() as stream:
        for row in map(json.loads, stream):
            if row["split"] != "train":
                continue
            clean = {key: row[key] for key in ("id", "context", "source", "group", "origin")}
            clean["input_key"] = sha256(alpha_key(clean["context"] + " " + clean["source"]).encode()).hexdigest()
            if clean["id"] in inputs:
                raise ValueError("Duplicate training ID")
            inputs[clean["id"]] = clean
    seen = set()
    with normalized_train.open() as stream:
        for row in map(json.loads, stream):
            sample = inputs[row["id"]]
            key = sample["input_key"]
            if row["id"] in seen or row["split"] != "train" or row["input_key"] != key or row["source"] != sample["source"]:
                raise ValueError("Invalid teacher catalog row")
            seen.add(row["id"])
            src = (row["source_ast_sha256"], row["normalized_source_sha256"])
            if source_hashes.setdefault(key, src) != src:
                raise ValueError("Non-unique source identity in frozen data")
            teachers[key].add(row["normalized_candidate_sha256"])
    if seen != inputs.keys() or len(seen) != 3708 or len(teachers) != 3568:
        raise ValueError("Incomplete train-only projection")
    output.mkdir(parents=True, exist_ok=False)
    prompts = output / "inputs.jsonl"
    exclusions = output / "reward-exclusions.jsonl"
    with prompts.open("x") as stream:
        for row in inputs.values():
            print(json.dumps(row, sort_keys=True), file=stream)
    with exclusions.open("x") as stream:
        for key in sorted(teachers):
            src, normalized = source_hashes[key]
            print(json.dumps(dict(input_key=key, source_ast_sha256=src, normalized_source_sha256=normalized,
                                  normalized_teacher_sha256=sorted(teachers[key])), sort_keys=True), file=stream)
    summary = dict(complete=True, inputs_sha256=file_hash(prompts), exclusions_sha256=file_hash(exclusions),
                   dataset_sha256=catalog_report["data_sha256"], original_catalog_sha256=file_hash(normalized_train),
                   normalizer_build_sha256=catalog_report["normalizer_build_sha256"], records=len(inputs),
                   unique_inputs=len(teachers), distinct_teacher_pairs=sum(map(len, teachers.values())),
                   source_sha256=file_hash(Path(__file__)))
    (output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--normalized-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project(args.data, args.normalized_train, args.output)
