"""Independent v3.7 credit replay for the RLVR child of the sealed SFT replica."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from audit_pivot32 import ROOT, file_hash, payload_hash, read, require, rows, write
from frontier_meter import meter
from safetensors.torch import load_file
import v37_audit_native as native
import v37_hard_credit_audit as original
import v37_hard_train as train
from v37_hard_policy import advantages, replay_masks
from v37_hard_reward import group_credit
from v37_hard_screen import trace_failures
from v37_next_native import PASS, seal, validate
from v37_timeout import checked_with_counterexample

ARM = "sft-rlvr"
STUDY = original.HARD.parent / ARM
LAYER = STUDY / "training" / ARM
OUT = STUDY / "training-audit"
PARENT = original.HARD.parent / "sft-only"
PARENT_PIN = "d86e8b5b3639793ad315d3ae9c57ed2fec9eaa972ca8580744125fb0673808fc"
HARD_PIN = "13e247d7f2d862cdf4c39c6bcad20f54afc8acdfd9a1dc890982ec747c4a1e8b"
PROMPT = ("id", "input_key", "prompt_sha256", "prompt_tokens", "bm25_example_ids")


def adapter_files(layer):
    return dict(
        adapter_sha256=file_hash(layer / "adapter/adapter_model.safetensors"),
        adapter_config_sha256=file_hash(layer / "adapter/adapter_config.json"),
    )


def parent_identity():
    validate(PARENT, PARENT_PIN)
    layer = PARENT / "training/sft-only"
    validate(layer)
    report = read(layer / "report.json")
    tensor = train.parameter_digest(load_file(layer / "adapter/adapter_model.safetensors", device="cpu"))
    require(
        report["complete"]
        and report["rest_adapter_sha256"] == tensor
        and all(report[k] == v for k, v in adapter_files(layer).items()),
        "Different SFT parent",
    )
    return dict(
        **adapter_files(layer),
        tensor_sha256=tensor,
        study_sha256=PARENT_PIN,
        training_sha256=file_hash(layer / "SHA256SUMS"),
        training_report_sha256=file_hash(layer / "report.json")
    )


def lineage(design, report, parent):
    initial = report["info"]["initial_adapter"]
    require(
        design["parent"] == report["parent"] == parent
        and initial["sha256"] == parent["tensor_sha256"]
        and initial["all_B_zero"] is False,
        "Wrong or uninitialized child adapter",
    )
    require(
        report["arm"] == ARM
        and report["complete"]
        and report.get("rest_adapter_sha256") is None
        and report.get("rest_updates", 0) == report.get("rest_examples", 0) == 0
        and report["groups"] == report["updates"] == report["steps"] == train.STEPS
        and report["draws"] == train.STEPS * train.GROUP
        and report["adapter_sha256"] != parent["adapter_sha256"],
        "Incomplete or mixed child ledger",
    )


def inputs_and_design():
    validate(original.HARD, HARD_PIN)
    validate(LAYER)
    spec, report = read(STUDY / "design.json"), read(LAYER / "report.json")
    parent = parent_identity()
    lineage(spec, report, parent)
    recipe = read(original.HARD / "design.json")["training"]
    schedule = ROOT / spec["training"]["curriculum"]["path"]
    require(
        spec["training"]["curriculum"] == recipe["curriculum"]
        and schedule == original.HARD / "curriculum.jsonl.gz"
        and file_hash(schedule) == recipe["curriculum"]["sha256"],
        "Not the sealed Hard B curriculum",
    )
    require(
        spec["training"] == dict(recipe, initialization=spec["initialization"])
        and report["settings"] == recipe["settings"]
        and recipe["reward"] == train.RECIPE
        and report["trainer_sha256"] == recipe["source_sha256"]["scripts/v37_hard_train.py"]
        and report["continuation_script_sha256"]
        == spec["registration_code_sha256"]
        == file_hash(ROOT / "scripts/v37_child_train.py")
        and report["base_revision"] == recipe["revision"]
        and report["base_receipt_sha256"] == recipe["base_receipt_sha256"]
        and all(file_hash(ROOT / p) == h for p, h in recipe["source_sha256"].items()),
        "Frozen RLVR or reward code changed",
    )
    events = LAYER / "training.jsonl.gz"
    require(
        report["ledger_sha256"] == payload_hash(events)
        and report["design_sha256"] == file_hash(STUDY / "design.json")
        and all(report[k] == v for k, v in adapter_files(LAYER).items()),
        "Unbound report or weights",
    )
    ordered = list(rows(schedule))
    require(
        len({r["input_key"] for r in ordered}) == len(ordered) == train.STEPS
        and all(r["status"] == "dead" and r["split"] == "train" for r in ordered)
        and report["ordered_inputs_sha256"] == train.prompt_digest([r["input_key"] for r in ordered]),
        "Unregistered or duplicate training source",
    )
    prior = original.HARD / "training/hard-b/training.jsonl.gz"
    design = dict(
        training_design=file_hash(STUDY / "design.json"),
        training_sha256=file_hash(LAYER / "SHA256SUMS"),
        parent=parent,
        reference_manifest=HARD_PIN,
        reference_ledger=file_hash(prior),
        curriculum=recipe["curriculum"],
        adapters={ARM: report["adapter_sha256"]},
        source=file_hash(Path(__file__)),
        dependencies={
            p: file_hash(ROOT / "scripts" / p)
            for p in (
                "v37_hard_credit_audit.py",
                "v37_hard_policy.py",
                "v37_hard_reward.py",
                "v37_hard_train.py",
                "v37_audit_native.py",
                "v37_next_compare.py",
                "v37_law_quality.py",
                "v37_timeout.py",
                "fullmenu406_verify.py",
            )
        },
        scope="706 RLVR groups only. Compare prompts and sampler seeds with Hard B, replay masks, "
        "alias shares and the RLOO floor. Check all credited spellings with fresh v3.7 "
        "workers at scopes 3–5, cardinality 8/3, 8/4, 16/4 and the original Z3 tiers.",
    )
    return ordered, report, design


def replay_credit(event, scale):
    """Recompute all rewards and both advantage vectors with the original implementation."""
    scores = deepcopy(event["scores"])
    metrics = group_credit(scores, scale)
    require(
        scores == event["scores"]
        and event["rewards"] == [x["reward"] for x in scores]
        and all(event["controller"][k] == v for k, v in metrics.items())
        and advantages(scores) == (event["raw_advantages"], event["advantages"]),
        "Changed group credit or advantage",
    )
    return metrics["next_repeat_scale"]


def check_group(event, ref, row, step, stops):
    require(
        event["stage"] == ref["stage"] == "rl"
        and "examples" not in event
        and event["step"] == ref["step"] == step
        and event["input_key"] == row["input_key"]
        and event["id"] == row["id"]
        and len(event["scores"]) == len(event["token_ids"]) == train.GROUP
        and all(event[k] == ref[k] for k in PROMPT)
        and event["seeds"] == ref["seeds"] == train.seed_group(step, row),
        "Training source, prompt or seed sequence changed",
    )
    horizon = train.SETTINGS["max_new_tokens"]
    require(
        replay_masks(event["token_ids"], stops, horizon) == event["masks"]
        and event["stopped"] == [p[-1] in stops for p in event["token_ids"]],
        "Sampler stops or token exclusion masks changed",
    )


def check_awards(event, row, ref, counters, surfaces, quality, incidents):
    """Use the original positive-support contract including typed timeout recovery."""
    key = row["input_key"]
    awards = Counter()
    for slot, (item, adv, raw) in enumerate(
        zip(event["scores"], event["advantages"], event["raw_advantages"], strict=True)
    ):
        v = item["verification"]
        n, t = item["normalized_candidate"], item["candidate"]
        counters["draws"] += 1
        if item["stress_required"]:
            counters["stress_tested"] += 1
            if not original.passes_stress(item["stress"], True):
                counters["failed_stress"] += 1
                require(item["reward"] <= 0 and adv <= 0, "Positive failed stress score")
        if any(a["status"] in {"TIMEOUT", "WORKER_ERROR"} for a in item["attempts"]):
            counters["retry_incidents"] += 1
            require(not item["can_reinforce"] and adv <= 0 and item["reward"] <= 0, "Credited a timeout")
        if v.get("recovery"):
            original.guard_incident(
                dict(verification=v, promoted=False, discovery=False, possible_discovery=False)
            )
            incidents.append(dict(label=ARM, input_key=key, slot=slot, candidate=t, verification=v))
        if not item["can_reinforce"]:
            require(adv == min(0.0, raw) and item["quality_reward"] == 0, "Advantage leakage")
            counters["positive_rejected_before_cap"] += int(raw > 0)
            counters["positive_rejected_after_cap"] += int(adv > 0)
            continue
        proof = dict(
            scope3=v, normalized_candidate=n, scopes4_5=item["scopes4_5"], unresolved=item["unresolved"]
        )
        require(
            v["typed"]
            and not item["unresolved"]
            and original.outside(v)
            and v["pipeline"] == native.PIPELINE
            and original.decision(proof, ref) == "verified"
            and original.passes_stress(item["stress"], "#" in t or "#" in row["source"])
            and adv == raw
            and item["quality_reward"] > 0,
            "Ineligible positive support",
        )
        counters["positive_advantages"] += int(adv > 0)
        awards[n] += item["quality_reward"]
        rec = surfaces.setdefault((key, t), dict(key=n, claims={ARM: []}))
        require(rec["key"] == n, "Conflicting normalization")
        rec["claims"][ARM].append(dict(slot=slot, status="verified"))
        quality.setdefault((key, t), set()).add(original.tier(item["quality"]))
    require(all(0 < total <= 3.0000001 for total in awards.values()), "Multiple awards per key")
    counters["credited_keys"] += len(awards)
    counters["groups_with_credit"] += int(bool(awards))
    counters["nontrivial_keys"] += sum(a > 1 for a in awards.values())


def collect(schedule, report, refs, tokenizer, stops):
    controls = (
        r for r in rows(original.HARD / "training/hard-b/training.jsonl.gz") if r["stage"] == "rl"
    )
    events = rows(LAYER / "training.jsonl.gz")
    counts, totals = Counter(), Counter()
    quality, surfaces, incidents = {}, {}, []
    scale = 1.0
    for step, (event, ref, row) in enumerate(zip(events, controls, schedule, strict=True), 1):
        check_group(event, ref, row, step, stops)
        totals.update(train.counts(event))
        if tokenizer is not None:
            receipt = {k: ref[k] for k in PROMPT}
            expected = ("rl", step, [(row, None, receipt)])
            scale = train.verify_event(event, expected, tokenizer, stops, scale)
        else:
            scale = replay_credit(event, scale)
        check_awards(event, row, refs[row["input_key"]], counts, surfaces, quality, incidents)
    require(
        all(report[k] == v for k, v in totals.items())
        and counts["draws"] == report["draws"]
        and counts["credited_keys"] == report["credited_keys"]
        and counts["positive_rejected_before_cap"] == report["clamped"],
        "Training totals changed",
    )
    return {ARM: dict(counts)}, surfaces, quality, incidents


def audit(out, ordered, report, design, base):
    live = base is not None
    if live:
        tokenizer, stops = train.replay_tokenizer(base)
        write(out / "design.json", dict(design, stop_ids=sorted(stops)))
    else:
        stored = read(out / "design.json")
        stops = set(stored["stop_ids"])
        require(stored == dict(design, stop_ids=sorted(stops)), "Audit inputs changed")
        tokenizer = None
    inputs = {r["input_key"]: r for r in ordered}
    refs = original.references(ordered)
    counts, surfaces, quality, incidents = collect(ordered, report, refs, tokenizer, stops)
    if live:
        start = time.monotonic()
        retries = []
        with TemporaryDirectory() as tmp, meter(tmp, native.RELEASE) as counters, trace_failures(
            retries
        ):
            Path(tmp, "observations/jdk.compiler").mkdir()
            with patch.object(native, "checked_native", checked_with_counterexample):
                original.check_native(out, inputs, refs, surfaces)
            original.check_incidents(out, inputs, incidents, True)
            require(not retries, "Independent positive replay required a retry")
            write(
                out / "timing.json",
                dict(native_wall_s=time.monotonic() - start, cuda_stream_s=0, **counters()),
            )
    else:
        original.check_incidents(out, inputs, incidents, False)
    checked, borderline = original.check_proof(out, inputs, refs, surfaces)
    require(
        not borderline and all(v["outcome"] in PASS for v in checked.values()),
        "Independent verification refuted a training award",
    )
    for r in rows(out / "stress.jsonl.gz"):
        k = r["input_key"]
        q = original.certify(inputs[k]["context"], r["source_tree"], r["candidate_tree"])
        require(quality[k, r["candidate"]] == {original.tier(q)}, "Law tier did not replay")
    if live:
        write(out / "summary.json", counts)
        seal(out)
    require(read(out / "summary.json") == counts, "Credit recount changed")
    return counts


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--native", action="store_true", help="Create and seal a fresh audit")
    cli.add_argument(
        "--base", type=Path, default=ROOT / "build/v3.7-next/base", help="Pinned tokenizer for --native"
    )
    args = cli.parse_args()
    if args.native:
        require(not OUT.exists(), "Refusing to overwrite a training audit")
    else:
        validate(OUT)
    source = inputs_and_design()
    if args.native:
        with TemporaryDirectory(dir=STUDY) as scratch:
            staging = Path(scratch) / "training-audit"
            staging.mkdir()
            counts = audit(staging, *source, args.base)
            staging.rename(OUT)
    else:
        counts = audit(OUT, *source, None)
    print(counts)


if __name__ == "__main__":
    main()
