#!/usr/bin/env python3
"""Audit a v3.6 retrieval bank built by hybrid.py recorded-bank."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rl.equality_explorer.data import alpha_key
from replicate import digest, jsonl, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def input_key(row):
    return sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()


def audit_split(work, folder):
    train = {}
    groups = defaultdict(set)
    held, held_groups = set(), set()
    for row in jsonl(work / "cohort/dataset/examples.jsonl"):
        key = input_key(row)
        if row["split"] == "train":
            train[row["id"]] = row
            groups[key].add(row["group"])
        elif row["split"] == "test":
            held.add(key)
            held_groups.add(row["group"])
        else:
            raise ValueError(f"Unknown split for {row['id']}")
    selected = {r["input_key"] for r in jsonl(work / "cohort/selection/selected.jsonl")}
    pilot = {input_key(r) for r in jsonl(folder / "training-inputs/train-schedule.jsonl")}
    reserve = {k for k in selected if int(sha256(("feedback-audit-v1:" + k).encode()).hexdigest(), 16) % 5 == 0}
    ambiguous = {k for k, memberships in groups.items() if len(memberships) > 1}
    categories = {"nontrain": held, "pilot_train": pilot, "prior_reserve": reserve, "ambiguous_group": ambiguous}
    excluded = set.union(*categories.values())
    embargo = list(jsonl(folder / "bank.embargo.jsonl"))
    require(len(embargo) == len(excluded) and {e["input_key"] for e in embargo} == excluded,
            "Bank embargo differs from the independently derived split")
    for item in embargo:
        reasons = {reason for reason, keys in categories.items() if item["input_key"] in keys}
        require(reasons == set(item["reasons"]), "Embargo reason differs")
    return train, selected, excluded, held_groups, {k: len(v) for k, v in categories.items()}


def checked_sources(source_repo, folder, work, report):
    explorer = "rl/equality_explorer/"
    commit = subprocess.check_output(["git", "-C", str(source_repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(source_repo), "diff", "--quiet", "HEAD", "--",
                    "rl/equality_explorer", "scripts/hybrid.py", "scripts/training_ledger.py"], check=True)
    source_paths = {"builder_sha256": "build_rewrite_bank.py", "retrieval_sha256": "rewrite_retrieval.py",
                    "normalizer_runtime_sha256": "normalizer_runtime.py", "transfer_source_sha256": "TransferCheck.java"}
    for field, name in source_paths.items():
        path = explorer + name
        committed = subprocess.check_output(["git", "-C", str(source_repo), "show", f"{commit}:{path}"])
        require(sha256(committed).hexdigest() == report[field] == digest(source_repo / path),
                f"Producer source differs from the report or the commit at {path}")
    receipt = read(folder / "protocol.json")
    require(receipt["release"] == read(source_repo / "deps/acgn.json")["commit"], "Wrong ACGN dependency")
    require(receipt["verifier_receipt"] == digest(source_repo / "build/verifier/build.json"),
            "Bound verifier build differs")
    data = work / "cohort/dataset/examples.jsonl"
    require(report["dataset_sha256"] == receipt["data_sha256"] == digest(data), "Dataset differs")
    check = {"index_sha256": folder / "bank.jsonl", "embargo_sha256": folder / "bank.embargo.jsonl",
             "selected_sha256": work / "cohort/selection/selected.jsonl",
             "pilot_train_sha256": folder / "training-inputs/train-schedule.jsonl",
             "normalizer_build_sha256": source_repo / "build/normalizer/build.json",
             "strict_class_sha256": source_repo / "build/verifier/classes/explorer/EqualityVerifier.class",
             "semantic_class_sha256": source_repo / "build/semantic/classes/explorer/SemanticVerifier.class"}
    for field, path in check.items():
        require(digest(path) == report[field], f"Changed bank input or output at {path}")
    return commit, receipt


def checked_trajectory(folder, work, report):
    archived = folder / "training-inputs/historical-direct706"
    original = read(ROOT / "evidence/training/direct706.json")
    require(read(archived / "report.json") == original and original["stage"] == "rl"
            and original["complete"] and original["updates"] == 706 and original["draws"] == 5648,
            "Unexpected archived direct-RLVR proposal receipt")
    trajectory = archived / "training.jsonl"
    require(digest(trajectory) == original["ledger_sha256"] == report["training_ledger_sha256"]
            and original["adapter_sha256"] == report["direct_adapter_sha256"], "Proposal parent mismatch")
    steps = list(jsonl(trajectory))
    for i, (step, ref) in enumerate(zip(steps, jsonl(work / "schedules/train.jsonl"), strict=True), 1):
        require((step["step"], step["id"], step["input_key"], step["seed"]) ==
                (i, ref["id"], ref["input_key"], ref["sampling_seed"]) and len(step["scores"]) == 8,
                f"Training schedule differs at update {i}")
    require(len(steps) == 706, "Incomplete training schedule")
    return steps, original


def check_pair(row, refs, train, selected, excluded, held_groups):
    key = input_key(row)
    require(key == row["input_key"] and key in selected and key not in excluded, "Unauthorized bank input")
    require(row["split"] == "train" and row["group"] not in held_groups, "Held-out group in bank")
    original = train[row["id"]]
    require(all(row[f] == original[f] for f in ("context", "source", "origin", "group", "split")),
            "Predicate differs from the train-split input")
    target = row["normalized_candidate"]
    require(row["normalized_source"] == refs[key]["normalized_source_sha256"]
            and set(row["teacher_keys"]) == set(refs[key]["normalized_teacher_sha256"])
            and target != row["normalized_source"] and target not in row["teacher_keys"], "Invalid exclusion keys")
    v = row["verification"]
    for label in ("source", "candidate"):
        normalized = row[label + "_norm"]
        require(normalized["normalized_sha256"] == row["normalized_" + label]
                and normalized["ast_sha256"] == v[label + "_ast_sha256"]
                and not normalized.get("unresolved_obligations"), "Normalization evidence differs")
    require(v["accepted"] and v["typed"] and v["scope"] == v["bitwidth"] == v["maxseq"] == 3
            and v["rewarder_score"] == v["correctness_reward"] == 1 and v["canonical_equal"] is False
            and v["command_rules"] == [] and v["source_canonical"] != v["candidate_canonical"],
            "Missing scope-three and outside-CanDis evidence")
    wider = row["scopes4_5"]
    require([(c["scope"], c["bitwidth"], c["maxseq"]) for c in wider] == [(4, 4, 4), (5, 4, 5)],
            "Wider-scope bounds differ")
    require(all(c["status"] == "BOUNDED_EQUIVALENT" and c["positive_sat"] and c["negative_sat"]
                and c["counterexample"] is False and c["solver"] == "sat4j" for c in [v, *wider]),
            "Missing SAT evidence in a bank entry")
    require(row["outside_mutation_menu"] == (target not in row["menu_keys"]), "Incorrect menu membership")
    return key, target


def audit(work, folder, source_repo):
    for file, item in read(ROOT / "replication/inputs.json").items():
        require(digest(work / file) == item["sha256"], f"Prepared input differs at {file}")
    library = read(ROOT / "replication/retrieval/manifest.json")["files"]
    require(digest(folder / "training-inputs/train-schedule.jsonl") == library["train-schedule.jsonl"]["sha256"],
            "Pilot schedule differs from the packaged reference")
    report = read(folder / "bank.report.json")
    require(report["complete"], "Bank build is incomplete")
    commit, protocol = checked_sources(source_repo, folder, work, report)
    steps, original = checked_trajectory(folder, work, report)
    train, selected, excluded, held_groups, excluded_counts = audit_split(work, folder)
    refs = {r["input_key"]: r for r in jsonl(work / "cohort/blind/selected-reward-exclusions.jsonl")}
    pairs, example_ids, groups = set(), set(), set()
    by_source = Counter()
    outside = 0
    for row in jsonl(folder / "bank.jsonl"):
        payload = {key: value for key, value in row.items() if key != "example_id"}
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        require(row["example_id"] == sha256(encoded).hexdigest(), "Bank example identifier differs from contents")
        pair = check_pair(row, refs, train, selected, excluded, held_groups)
        require(pair not in pairs and row["example_id"] not in example_ids, "Repeated normalized pair or example")
        pairs.add(pair)
        example_ids.add(row["example_id"])
        groups.add(row["group"])
        outside += int(row["outside_mutation_menu"])
        provenance = row["provenance"]
        require(bool(provenance), "Missing proposal provenance")
        by_source.update({p["kind"] for p in provenance})
        for item in provenance:
            require(1 <= item["ordinal"] <= 8, "Proposal ordinal outside group")
            if item["kind"] == "seeded_mutation":
                continue
            require(item["kind"] == "direct_rlvr", "Unknown proposal origin")
            require(1 <= item["step"] <= len(steps), "Direct training step outside trajectory")
            step = steps[item["step"] - 1]
            draw = step["scores"][item["ordinal"] - 1]
            require(item["ledger_sha256"] == original["ledger_sha256"] and step["input_key"] == pair[0]
                    and draw["candidate"] == row["candidate"]
                    and draw["training_reward"]["novelty_decision"] == "first_normalized_nonteacher",
                    "Direct proposal differs from its archived training draw")
    bank_inputs = {k for k, _ in pairs}
    require(len(pairs) == report["entries"] and len(bank_inputs) == report["inputs"]
            and len(groups) == report["group_count"] and outside == report["outside_menu"]
            and dict(by_source) == report["by_source"], "Reconstructed bank totals differ")
    archive = ROOT / "replication/retrieval/rewrite-bank.jsonl.gz"
    archived_bank = gzip.decompress(archive.read_bytes())
    require(sha256(archived_bank).hexdigest() == library["rewrite-bank.jsonl"]["sha256"],
            "Historical bank differs from its frozen manifest")
    historical = {(r["input_key"], r["normalized_candidate"]) for r in map(json.loads, archived_bank.splitlines())}
    return {"kind": "initial-training-bank-archived-proposals-fresh-verification",
            "artifact_source_commit": commit, "acgn_commit": protocol["release"],
            "proposal_intake": {"historical_training_run": original["source_run"],
                "training_acgn_commit": read(ROOT / "evidence/historical/manifest.json")["release_commit"],
                "base_revision": original["base_revision"], "adapter_sha256": original["adapter_sha256"],
                "ledger_sha256": original["ledger_sha256"], "updates": len(steps), "draws": original["draws"],
                "selection": "First normalized nonteacher discoveries in the historical direct-RLVR ledger, plus seeded mutation of eligible training predicates."},
            "build_report": report,
            "audit": {"complete": True, "rows_checked": len(pairs), "distinct_training_inputs": len(bank_inputs),
                "excluded_key_counts": excluded_counts, "distinct_excluded_keys": len(excluded),
                "bank_inputs_in_excluded_keys": len(bank_inputs & excluded),
                "heldout_group_overlaps": len(groups & held_groups),
                "historical_pair_intersection": len(pairs & historical), "v36_only": len(pairs - historical),
                "historical_only": len(historical - pairs)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True, help="output directory of hybrid.py recorded-bank")
    parser.add_argument("--source-repo", type=Path, default=ROOT, help="artifact checkout used by the bank producer")
    parser.add_argument("--output", type=Path, help="new receipt path; default is stdout")
    args = parser.parse_args()
    result = audit(args.work.resolve(), args.bank.resolve(), args.source_repo.resolve())
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
