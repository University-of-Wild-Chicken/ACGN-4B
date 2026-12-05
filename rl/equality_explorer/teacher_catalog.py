"""Resolve every teacher target within one dataset split, before prompt deduplication."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from .data import alpha_key


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def catalog(args):
    data_hash = digest(args.data)
    expected_data = json.loads((args.data.parent / "summary.json").read_text())["sha256"]
    if data_hash != expected_data:
        raise ValueError("Dataset digest differs from its manifest")
    receipt = json.loads(args.verifier_receipt.read_text())
    classes = Path(__file__).resolve().parent
    files = [classes / n for n in ("FormulaShape.java", "DiscoveryShape.java")]
    jar_hashes = {Path(path).name: h for path, h in receipt["sha256"].items() if path.endswith(".jar")}
    if any(digest(args.source_root / "lib" / n) != h for n, h in jar_hashes.items()):
        raise ValueError("Verifier library changed")
    if digest(files[0]) != receipt["sha256"]["rl/equality_explorer/FormulaShape.java"]:
        raise ValueError("FormulaShape differs from the training verifier")

    records, by_key = {}, {}
    with args.data.open() as stream:
        for row in map(json.loads, stream):
            if row["split"] != args.split:
                continue
            key = sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()
            text = (row["context"], row["source"])
            # Candidate ASTs name masked signatures/fields relative to their context.
            # Reject inconsistent spellings rather than comparing incompatible raw hashes.
            if by_key.setdefault(key, text) != text:
                raise ValueError("Common input key with different source namespace or text")
            if row["id"] in records:
                raise ValueError("Duplicate dataset ID")
            records[row["id"]] = dict(row, input_key=key)
    if not records:
        raise ValueError("No dataset rows for selected split")

    request = []
    for row in records.values():
        request.append(dict(id=row["id"], context=row["context"], source=row["source"], candidate=row["target"],
                            alpha_context=row["context"], alpha_source=row["source"], alpha_candidate=row["target"]))
    # The same shape checker as the independent discovery audit reads labeled
    # targets as formulas. No candidate search or SAT calls enter teacher membership.
    jar_path = str(args.source_root / "lib" / "*")
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(["javac", "--release", "17", "-cp", jar_path, "-d", temp, *files], check=True)
        response = subprocess.run(["java", "-XX:ActiveProcessorCount=2", "-Xmx512m", "-cp",
                                   temp + os.pathsep + jar_path, "explorer.DiscoveryShape"],
                                  input="".join(json.dumps(x) + "\n" for x in request),
                                  text=True, stdout=subprocess.PIPE, check=True)
    scanned, scan_hash = {}, None
    if args.train_scan:
        if args.split != "train":
            raise ValueError("A training scan can only validate the training catalog")
        scan_hash = digest(args.train_scan)
        scan_summary = json.loads(args.train_scan.with_name("scan-report.json").read_text())
        if not scan_summary["complete"] or scan_summary["file_sha256"] != scan_hash or scan_summary["data_sha256"] != data_hash:
            raise ValueError("Training scan identity mismatch")
        with args.train_scan.open() as stream:
            scanned = {r["id"]: r for r in map(json.loads, stream)}
        if scanned.keys() != records.keys():
            raise ValueError("Training scan row set differs from catalog")
    targets = defaultdict(set)
    catalog_rows = []
    seen = set()
    for payload in response.stdout.splitlines():
        shape = json.loads(payload)
        rid = shape["id"]
        if rid in seen:
            raise ValueError("Repeated parser response")
        seen.add(rid)
        row = records[rid]
        source, candidate = shape["source_ast_sha256"], shape["candidate_ast_sha256"]
        if scanned:
            old = scanned[rid]
            v = old["verification"]
            if (old["split"], old["input_key"], old["source"], old["teacher"], v["source_ast_sha256"], v["candidate_ast_sha256"]) != (
                    "train", row["input_key"], row["source"], row["target"], source, candidate):
                raise ValueError(f"Training-time teacher identity mismatch at {rid}")
        targets[row["input_key"]].add(candidate)
        catalog_rows.append(dict(id=rid, split=args.split, input_key=row["input_key"], origin=row["origin"],
                                 supervision=row["supervision"], source_ast_sha256=source,
                                 candidate_ast_sha256=candidate, source=row["source"], teacher=row["target"]))
    if seen != records.keys():
        raise ValueError("Missing parser response")
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / (args.split + ".jsonl")
    summary_path = path.with_name(args.split + "-report.json")
    if path.exists() or summary_path.exists():
        raise FileExistsError(path)
    rows_json = "".join(json.dumps(row, sort_keys=True) + "\n" for row in catalog_rows)
    path.write_text(rows_json)
    report = dict(complete=True, split=args.split, rows=len(catalog_rows), input_keys=len(by_key),
                  distinct_teacher_pairs=sum(map(len, targets.values())),
                  inputs_multiple_distinct_answers=sum(len(v) > 1 for v in targets.values()),
                  distinct_answers_per_input_histogram=dict(Counter(map(len, targets.values()))),
                  data_sha256=data_hash, catalog_sha256=digest(path), train_scan_sha256=scan_hash,
                  matched_scan_rows=len(scanned), verifier_receipt_sha256=digest(args.verifier_receipt),
                  code_sha256={p.name: digest(p) for p in [Path(__file__), classes / "data.py", classes / "vocab.py", *files]})
    temporary = summary_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(summary_path)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("train", "test"))
    parser.add_argument("--verifier-receipt", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--train-scan", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    catalog(parser.parse_args())


if __name__ == "__main__":
    main()
