#!/usr/bin/env python3
"""Recount the frozen matched-706 experiment from its recorded per-draw evidence, offline."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
from auditors.audit_matched import check_scope3, outside, scoped

BUNDLE = Path(__file__).resolve().parent
ARMS = ("untuned", "direct", "sft_rlvr", "uniform")
SCOPES = (4, 5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decompress(path, expected=None):
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    if expected is not None:
        require(digest(data) == expected, f"Uncompressed digest differs at {path}")
    return data


def rows(path, expected=None):
    return [json.loads(line) for line in decompress(path, expected).splitlines()]


def check_files(bundle):
    seen = set()
    for line in (bundle / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        require(
            not path.is_absolute() and ".." not in path.parts and name not in seen,
            f"Invalid manifest entry {name}",
        )
        require(
            digest((bundle / path).read_bytes()) == expected, f"Archive digest differs at {name}"
        )
        seen.add(name)
    require(
        {"recount.py", "training_replay.py", "comparison.json"} <= seen,
        "Incomplete bundle manifest",
    )


def check_references(bundle, repo):
    protocol = read(bundle / "provenance/protocol.json")
    recipe = read(bundle / "provenance/recipe.json")
    native_refs = read(bundle / "independent/references.json")
    require(
        digest((bundle / "provenance/protocol.json").read_bytes())
        == native_refs["protocol_sha256"],
        "Protocol receipt differs",
    )
    require(
        (bundle / "provenance/artifact-commit.txt").read_text().strip()
        == protocol["artifact_commit"]
        == native_refs["artifact"],
        "Artifact commit differs",
    )
    require(
        read(repo / "deps/acgn.json") == protocol["acgn"] == read(bundle / "provenance/acgn.json"),
        "ACGN pin differs",
    )
    require(
        native_refs["acgn"] == recipe["acgn_commit"] == protocol["acgn"]["commit"],
        "Dependency commit differs",
    )
    require(
        recipe["base_receipt_sha256"]
        == digest((repo / "replication/qwen3.5-4b.json").read_bytes()),
        "Qwen base receipt differs",
    )
    require(
        recipe["input_manifest_sha256"] == digest((repo / "replication/inputs.json").read_bytes()),
        "Input manifest differs",
    )
    require(
        digest((bundle / "auditors/check_references.py").read_bytes())
        == native_refs["auditor_sha256"],
        "Reference audit program differs",
    )
    raw = {}
    for name, receipt in read(repo / "replication/inputs.json").items():
        data = decompress(repo / "replication/inputs" / (name + ".gz"), receipt["sha256"])
        require(len(data) == receipt["bytes"], f"Input size differs at {name}")
        raw[name] = data
    registry = json.loads(decompress(repo / "evidence/historical/references.json.gz"))
    schedules = {
        split: [json.loads(line) for line in raw["schedules/" + split + ".jsonl"].splitlines()]
        for split in ("train", "heldout")
    }
    train_refs = {
        r["input_key"]: r
        for r in map(json.loads, raw["cohort/blind/selected-reward-exclusions.jsonl"].splitlines())
    }
    for split, count in [("train", 706), ("heldout", 649)]:
        keys = [r["input_key"] for r in schedules[split]]
        ref = registry if split == "heldout" else train_refs
        source = "source" if split == "heldout" else "normalized_source_sha256"
        teachers = "teachers" if split == "heldout" else "normalized_teacher_sha256"
        require(
            len(set(keys)) == len(keys) == count and set(keys) == set(ref),
            f"{split} schedule differs",
        )
        ordered = [(k, ref[k][source], sorted(ref[k][teachers])) for k in keys]
        receipt = native_refs[split]
        require(
            digest(json.dumps(ordered, separators=(",", ":")).encode())
            == receipt["ordered_source_teacher_sha256"],
            f"{split} reference registry differs from fresh JVM normalization",
        )
        require(
            count == receipt["inputs"]
            and sum(len(t) for _, _, t in ordered) == receipt["distinct_teacher_pairs"],
            f"{split} teacher counts differ",
        )
    require(not set(registry).intersection(train_refs), "Overlapping training and held-out sources")
    return protocol, raw, schedules["heldout"], registry


def transferable(checks):
    return (
        isinstance(checks, list)
        and len(checks) == 2
        and all(scoped(check, scope) for check, scope in zip(checks, SCOPES))
    )


def native_outcome(case, ref):
    v = case["scope3"]
    if not (scoped(v, 3) and v["accepted"] and v["correctness_reward"] == v["rewarder_score"] == 1):
        return "scope3_" + v["status"]
    if not transferable(case["scopes4_5"]):
        return "larger_scope_rejected"
    key = case["normalized_candidate"]
    if key == ref["source"]:
        return "normalized_input"
    if key in ref["teachers"]:
        return "normalized_teacher"
    if case["canonicalization_unknown"]:
        return "can_dis_unknown"
    if not outside(v):
        return "recognized_or_no_explicit_disagreement"
    return "normalization_unknown" if case["unresolved_normalization"] else "confirmed"


def check_native(bundle, arm, surfaces, references, found, summary, protocol):
    folder = bundle / "native-confirm" / arm
    receipt = read(folder / "receipt.json")
    require(
        receipt["complete"] and receipt["fresh_native_workers"] and receipt["arm"] == arm,
        f"Incomplete {arm} native replay",
    )
    require(
        receipt["artifact_commit"] == protocol["artifact_commit"]
        and receipt["acgn"] == protocol["acgn"]["commit"],
        f"{arm} native source differs",
    )
    require(
        receipt["draw_ledger_sha256"] == summary["draws_sha256"]
        and receipt["discovery_ledger_sha256"] == summary["discoveries_sha256"],
        f"{arm} native evidence linked to other draws",
    )
    require(
        receipt["source_sha256"] == digest((bundle / "auditors/native_confirm.py").read_bytes()),
        f"{arm} native replay program differs",
    )
    cases = rows(folder / "verdicts.jsonl.gz", receipt["details_sha256"])
    confirmed, possible, unresolved, checked = set(), set(), set(), set()
    outcomes = Counter()
    for case in cases:
        k, candidate = case["input_key"], case["candidate"]
        ident = k, candidate
        require(
            ident in surfaces and ident not in checked, f"{arm} unexpected native surface {ident}"
        )
        checked.add(ident)
        expected = surfaces[ident]
        require(
            case["ordinals"] == [r["ordinal"] for r in expected],
            f"{arm} native surface ordinals differ",
        )
        r = expected[0]
        require(
            case["id"] == r["id"] and case["normalized_candidate"] == r["normalized_candidate"],
            f"{arm} native candidate differs",
        )
        require(
            case["normalized_source"] == references[k]["source"]
            and sorted(case["normalized_teacher_keys"]) == sorted(references[k]["teachers"]),
            f"{arm} native exclusions differ",
        )
        require(
            case["canonicalization_unknown"]
            == (r["verification"].get("canonical_status") == "CANONICAL_ERROR"),
            f"{arm} CanDis determination changed",
        )
        fields = (
            "typed",
            "accepted",
            "status",
            "candidate_ast_sha256",
            "source_ast_sha256",
            "counterexample",
            "positive_sat",
            "negative_sat",
            "rewarder_score",
            "correctness_reward",
            "canonical_equal",
            "source_canonical",
            "candidate_canonical",
            "command_rules",
        )
        require(
            all(case["scope3"].get(f) == r["verification"].get(f) for f in fields),
            f"{arm} independent native verdict differs",
        )
        outcome = native_outcome(case, references[k])
        require(case["outcome"] == outcome, f"{arm} native classification differs")
        pair = k, case["normalized_candidate"]
        if outcome == "confirmed":
            confirmed.add(pair)
        if outcome == "can_dis_unknown":
            possible.add(pair)
        if outcome == "normalization_unknown":
            unresolved.add(pair)
        outcomes[outcome] += 1
    require(
        checked == set(surfaces) and confirmed == found,
        f"{arm} native coverage or discoveries differ",
    )
    require(
        dict(outcomes) == receipt["outcomes_by_distinct_surface"], f"{arm} native outcomes differ"
    )
    require(
        receipt["confirmed_distinct"] == len(found)
        and receipt["confirmed_inputs"] == len({k for k, _ in found}),
        f"{arm} native totals differ",
    )
    require(
        sorted(possible - found) == sorted(map(tuple, receipt["canonical_unknown_pairs"]))
        and sorted(unresolved - found)
        == sorted(map(tuple, receipt["normalization_unknown_pairs"])),
        f"{arm} classified uncertainty differs",
    )
    return len((possible | unresolved) - found)


def replay_heldout(bundle, arm, schedule, references, protocol):
    folder = bundle / "scored" / arm
    summary = read(folder / "summary.json")
    require(
        summary["complete"]
        and summary["arm"] == arm
        and summary["acgn_commit"] == protocol["acgn"]["commit"],
        f"{arm} scoring receipt differs",
    )
    require(
        summary["verifier_build_sha256"]
        == digest((bundle / "provenance/verifier-build.json").read_bytes()),
        f"{arm} verifier build differs",
    )
    require(
        summary["normalizer_sha256"] == protocol["sha256"]["build/normalizer/build.json"],
        f"{arm} normalizer differs",
    )
    require(
        summary["cohort_sha256"] == digest("\n".join(r["input_key"] for r in schedule).encode()),
        f"{arm} cohort differs",
    )
    draws = rows(folder / "draws.jsonl.gz", summary["draws_sha256"])
    discoveries = rows(folder / "discoveries.jsonl.gz", summary["discoveries_sha256"])
    require(len(draws) == 8 * len(schedule) == 5192, f"{arm} draw budget differs")
    generated = None
    if arm != "uniform":
        gen = bundle / "generated" / arm
        metadata = read(gen / "report.json")
        require(
            metadata["complete"]
            and metadata["stage"] == "evaluate"
            and metadata["inputs"] == 649
            and metadata["draws"] == 5192,
            f"{arm} generation receipt differs",
        )
        parent = (
            None
            if arm == "untuned"
            else read(bundle / "training" / arm / "report.json")["adapter_sha256"]
        )
        require(
            metadata.get("parent_adapter_sha256") == parent
            and metadata["base_revision"] == protocol["qwen_revision"],
            f"{arm} held-out model lineage differs",
        )
        generated = rows(gen / "candidates.jsonl.gz", metadata["ledger_sha256"])
        require(len(generated) == 649, f"{arm} generation incomplete")
    counts = Counter()
    found, surfaces, credited = set(), defaultdict(list), []
    for i, record in enumerate(schedule):
        k = record["input_key"]
        group = draws[8 * i : 8 * i + 8]
        if generated is not None:
            g = generated[i]
            require(
                (g["id"], g["input_key"], g["seed"]) == (record["id"], k, record["sampling_seed"]),
                f"{arm} generated schedule differs",
            )
            require(
                g["candidates"] == [r["candidate"] for r in group],
                f"{arm} generated candidates differ",
            )
        seen = set()
        ref = references[k]
        for j, r in enumerate(group, 1):
            require(
                (r["input_key"], r["id"], r["ordinal"]) == (k, record["id"], j),
                f"{arm} draw order differs",
            )
            v, dst = r["verification"], r["normalized_candidate"]
            check_scope3(v)
            repeated = v["typed"] and dst in seen
            require(repeated == r["typed_repeat"], f"{arm} repeat flag differs at {k} #{j}")
            if v["typed"]:
                require(
                    isinstance(dst, str)
                    and len(dst) == 64
                    and v["source_ast_sha256"] == ref["source_ast"],
                    f"{arm} normalized draw differs",
                )
                seen.add(dst)
            else:
                require(dst is None, f"{arm} untyped normalized draw")
            pair = (k, dst)
            eligible = (
                v["accepted"] and outside(v) and dst != ref["source"] and dst not in ref["teachers"]
            )
            checks = r["scopes4_5"]
            if eligible:
                require(
                    isinstance(checks, list)
                    and [c["scope"] for c in checks] == [4, 5]
                    and all(c["status"] not in ("ERROR", "TIMEOUT") for c in checks),
                    f"{arm} incomplete transfer checks",
                )
            else:
                require(checks is None, f"{arm} unexpected transfer checks")
            qualifies = (
                eligible
                and transferable(checks)
                and not r.get("unresolved_normalization")
                and pair not in found
            )
            require(bool(qualifies) == r["discovery"], f"{arm} novelty differs at {k} #{j}")
            if qualifies:
                found.add(pair)
                credited.append(
                    dict(
                        input_key=k,
                        id=r["id"],
                        first_draw=j,
                        candidate=r["candidate"],
                        normalized_source=ref["source"],
                        excluded_teacher_keys=sorted(ref["teachers"]),
                        normalized_candidate=dst,
                        scope3=v,
                        scopes4_5=checks,
                    )
                )
            if (
                qualifies
                or v.get("canonical_status") == "CANONICAL_ERROR"
                or (v["accepted"] and v.get("canonical_equal") is not True)
            ):
                surfaces[(k, r["candidate"])].append(r)
            counts.update(
                draws=1,
                typed=int(v["typed"]),
                typed_repeats=int(repeated),
                accepted=int(v["accepted"]),
                syntax_positive=int(v["syntax_reward"] > 0),
            )
    require(
        [{k: r[k] for k in expected} for r, expected in zip(discoveries, credited)] == credited
        and len(discoveries) == len(credited),
        f"{arm} discovery list differs",
    )
    metrics = dict(
        inputs=len(schedule),
        **counts,
        discoveries=len(found),
        discovery_inputs=len({k for k, _ in found}),
        typed_repeat_rate=counts["typed_repeats"] / counts["typed"],
    )
    require(
        all(summary[k] == value for k, value in metrics.items()), f"{arm} primary metrics differ"
    )
    independent = read(bundle / "independent" / ("heldout-" + arm + ".json"))
    require(
        independent["programme_sha256"]
        == digest((bundle / "auditors/audit_matched.py").read_bytes())
        and independent["ledger_sha256"] == summary["draws_sha256"],
        f"{arm} independent recount linked to other data",
    )
    require(
        all(
            independent[k] == metrics[k]
            for k in (
                "draws",
                "typed",
                "typed_repeats",
                "accepted",
                "typed_repeat_rate",
                "discovery_inputs",
            )
        )
        and independent["distinct_verified"] == len(found),
        f"{arm} independent totals differ",
    )
    require(
        digest(json.dumps(sorted(found), separators=(",", ":")).encode())
        == independent["pair_set_sha256"],
        f"{arm} independent normalized pairs differ",
    )
    metrics["unconfirmed_pairs_after_native_replay"] = check_native(
        bundle, arm, surfaces, references, found, summary, protocol
    )
    return metrics


def prepare_native_work(bundle, raw, output):
    require(not output.exists(), f"Choose a new native work directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".matched-706-") as staging:
        work = Path(staging) / "work"
        work.mkdir()
        for name, data in raw.items():
            path = work / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (work / "evidence").mkdir()
        shutil.copyfile(
            bundle / "provenance/artifact-commit.txt", work / "evidence/artifact-commit.txt"
        )
        shutil.copyfile(bundle / "provenance/recipe.json", work / "recipe.json")
        for arm in ARMS:
            source = bundle / "scored" / arm
            target = work / "scored" / arm
            target.mkdir(parents=True)
            summary = read(source / "summary.json")
            shutil.copyfile(source / "summary.json", target / "summary.json")
            for name in ("draws", "discoveries"):
                data = decompress(source / (name + ".jsonl.gz"), summary[name + "_sha256"])
                (target / (name + ".jsonl")).write_bytes(data)
        work.rename(output)


def main():
    from training_replay import replay_sft, replay_training

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--repo",
        type=Path,
        default=BUNDLE.parents[2],
        help="artifact repository containing the shared inputs",
    )
    cli.add_argument(
        "--materialize-native-work",
        type=Path,
        metavar="NEW_DIRECTORY",
        help="also expand verified solver inputs and scored ledgers for optional fresh JVM replay",
    )
    args = cli.parse_args()
    repo = args.repo.resolve()
    check_files(BUNDLE)
    protocol, raw, schedule, refs = check_references(BUNDLE, repo)
    heldout = {arm: replay_heldout(BUNDLE, arm, schedule, refs, protocol) for arm in ARMS}
    sft = replay_sft(BUNDLE, repo)
    training = {arm: replay_training(BUNDLE, repo, arm) for arm in ("direct", "sft_rlvr")}
    comparison = read(BUNDLE / "comparison.json")
    require(
        set(comparison["arms"]) == set(ARMS)
        and comparison["inputs"] == len(schedule)
        and comparison["seed"] == protocol["seed"]
        and comparison["acgn_commit"] == protocol["acgn"]["commit"],
        "Primary comparison cohort or arms differ",
    )
    for arm, primary in comparison["arms"].items():
        require(
            all(heldout[arm][k] == v for k, v in primary.items()), f"{arm} final comparison differs"
        )
    independent = read(BUNDLE / "independent/comparison.json")
    require(
        set(independent["arms"]) == set(ARMS)
        and set(independent["training"]) == set(training)
        and independent["matched_training_inputs"] == 706
        and independent["matched_heldout_inputs"] == 649,
        "Independent comparison cohort or arms differ",
    )
    for arm, results in independent["arms"].items():
        require(
            all(
                heldout[arm][k] == results[k]
                for k in (
                    "draws",
                    "typed",
                    "typed_repeats",
                    "typed_repeat_rate",
                    "discovery_inputs",
                )
            )
            and heldout[arm]["discoveries"] == results["distinct_verified"],
            f"{arm} independent comparison differs",
        )
    for arm, entry in independent["training"].items():
        require(
            all(training[arm][k] == entry[k] for k in ("updates", "draws", "typed"))
            and training[arm]["discoveries"] == entry["novelty"],
            f"{arm} independent training comparison differs",
        )
    bootstrap = read(BUNDLE / "independent/paired-bootstrap.json")
    require(
        bootstrap["inputs"] == 649
        and bootstrap["resamples"] == 20000
        and bootstrap["seed"] == protocol["seed"],
        "Bootstrap receipt differs",
    )
    for arm in ARMS:
        require(
            bootstrap["ledger_sha256"][arm]
            == read(BUNDLE / "scored" / arm / "summary.json")["draws_sha256"],
            f"{arm} bootstrap cohort differs",
        )
    for comparison, stats in bootstrap["pairs"].items():
        left, right = (heldout[a] for a in comparison.split("_minus_"))
        require(
            math.isclose(
                stats["typed_repeat_percentage_point_difference"]["observed"],
                100 * (left["typed_repeat_rate"] - right["typed_repeat_rate"]),
                abs_tol=1e-12,
            )
            and stats["discoveries_difference_at_fixed_cohort_size"]["observed"]
            == left["discoveries"] - right["discoveries"],
            f"{comparison} bootstrap contrast differs",
        )
    if args.materialize_native_work is not None:
        prepare_native_work(BUNDLE, raw, args.materialize_native_work.resolve())
    print(
        json.dumps(
            dict(
                seed=protocol["seed"],
                acgn=protocol["acgn"]["commit"],
                sft=sft,
                training=training,
                heldout=heldout,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
