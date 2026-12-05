#!/usr/bin/env python3
"""Recheck every historically credited surface from the four matched at-eight arms on v3.6."""
import argparse
import gzip
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from replay_results import DATA, check_files, equivalent, rows

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl.equality_explorer import transfer_check
from rl.equality_explorer.data import alpha_key
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.verifier import Verifier

ARMS = ("direct706", "sft706", "untuned", "uniform")


def classify(v, bigger):
    infra = {"TIMEOUT", "ERROR", "CANONICAL_ERROR", "INFRA_ERROR", "WORKER_ERROR"}
    if len(bigger) != 2 or v.get("status") in infra or any(c.get("status") in infra for c in bigger):
        return "unresolved"
    if not equivalent(v, 3) or not all(equivalent(probe, scope)
                                       for probe, scope in zip(bigger, (4, 5))):
        return "semantic_or_typing_disagreement"
    if v.get("rewarder_score") != 1 or v.get("accepted") is not True:
        return "rewarder_or_acceptance_disagreement"
    if v.get("canonical_equal") is True or v.get("command_rules"):
        return "recognized_by_v3.6"
    if (v.get("canonical_equal") is False and v.get("source_canonical") and
        v.get("candidate_canonical") and v["source_canonical"] != v["candidate_canonical"] and
        v.get("command_rules") == []):
        return "confirmed_outside_v3.6"
    return "unresolved"



def normalized_key(normalizer, context, formula):
    value = normalizer.normalize(context, formula)
    if value.get("unresolved_obligations"):
        raise ValueError(f"Unresolved normalization for {formula!r}")
    return value["normalized_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((DATA / "manifest.json").read_text())
    paths = ["at8/" + arm + ".jsonl" for arm in ARMS]
    names = ["inputs.jsonl", *paths]
    check_files({p: manifest["files"][p] for p in names})
    schedule = {row["input_key"]: row for row in rows("inputs.jsonl")}
    pairs = defaultdict(list)
    for arm, path in zip(ARMS, paths):
        for row in rows(path):
            if row["discovery"]:
                pair = (row["input_key"], row["candidate"])
                pairs[pair].append(dict(arm=arm, ordinal=row["ordinal"],
                                        historical_normalized_key=row["normalized_candidate"]))
    dataset_path = "cohort/dataset/examples.jsonl"
    replication = ROOT / "replication"
    data = gzip.decompress((replication / "inputs" / (dataset_path + ".gz")).read_bytes())
    dataset_digest = hashlib.sha256(data).hexdigest()
    expected_digest = json.loads((replication / "inputs.json").read_text())[dataset_path]["sha256"]
    if dataset_digest != expected_digest:
        raise ValueError("Archived teacher dataset digest mismatch")
    teachers = defaultdict(set)
    for line in data.splitlines():
        r = json.loads(line)
        if r["split"] == "test":
            k = hashlib.sha256(alpha_key(r["context"] + " " + r["source"]).encode()).hexdigest()
            teachers[k].add(r["target"])
    subprocess.run([str(ROOT / "scripts/verifier_build.sh")], check=True, cwd=ROOT)
    release = ROOT / ".deps/acgn-v3.6"
    toolchain = json.loads((ROOT / "build/verifier/build.json").read_text())
    counts = defaultdict(Counter)
    fresh_pairs = defaultdict(set)
    evidence = []
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        worker = transfer_check.Worker(transfer_check.build(tmp, release), timeout=45)
        try:
            with Verifier(ROOT / "build/verifier/classes", release, timeout=45) as verifier, \
                    RewriteNormalizer(ROOT / "build/normalizer", release) as normalizer:
                for (k, candidate), origins in sorted(pairs.items()):
                    record = schedule[k]
                    v = verifier.score(record["context"], record["source"], candidate)
                    req = dict(record, candidate=candidate)
                    larger = worker.check(req)["checks"]
                    outcome = classify(v, larger)
                    ctx = record["context"]
                    dst = normalized_key(normalizer, ctx, candidate)
                    src = normalized_key(normalizer, ctx, record["source"])
                    known = sorted({normalized_key(normalizer, ctx, text) for text in teachers[k]})
                    if not known:
                        raise ValueError(f"Missing historical teacher for {k}")
                    if dst == src or dst in known:
                        outcome = "normalized_input_or_teacher"
                    normalization = dict(source=src, teachers=known, candidate=dst)
                    for origin in origins:
                        counts[origin["arm"]][outcome] += 1
                        if outcome == "confirmed_outside_v3.6":
                            fresh_pairs[origin["arm"]].add((k, dst))
                    evidence.append(dict(input_key=k, candidate=candidate, origins=origins,
                                         result=outcome, normalization=normalization, scope3=v, scopes4_5=larger))
        finally:
            worker.close()
    summary = dict(analysis="All historically credited occurrences in the four matched eight-draw arms, sharing native checks for identical input/surface pairs",
                   historical_acgn=manifest["release_commit"], fresh_acgn=toolchain["build"]["acgn"],
                   fresh_worker_inputs=toolchain["build"]["inputs_sha256"],
                   historical_inputs={p: manifest["files"][p]["sha256"] for p in names},
                   teacher_dataset_sha256=dataset_digest, distinct_input_surfaces=len(evidence), counts=counts,
                   distinct_confirmed_per_arm={a:len(fresh_pairs[a]) for a in ARMS}, checks=evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n")
    print(json.dumps(dict(distinct_input_surfaces=len(evidence), counts=counts), sort_keys=True))


if __name__ == "__main__":
    main()
