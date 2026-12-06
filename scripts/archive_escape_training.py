"""Package the measured escape-gated adapter and training evidence after complete native replays."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replicate
from scripts.audit_escape_training import check
from scripts.symmetric_archive import optimization_audit
from rl.equality_explorer.qlora_train import write_json


REFERENCE = ROOT/"evidence/v3.6/frontier/symmetric/training"


def paired_trace(training):
    summary = {"groups": 0, "identical_sequences": 0}
    shifts = {k: defaultdict(Counter) for k in ("previous", "escape")}
    fields = ("token_ids", "rewards", "advantages", "replayed_logprob_sums", "loss", "gradient_norm")
    first_difference = dict.fromkeys(fields)
    with gzip.open(REFERENCE/"training.jsonl.gz", "rt") as old, (training/"training.jsonl").open() as new:
        for original, gated in zip(map(json.loads, old), map(json.loads, new), strict=True):
            check(all(original[k] == gated[k] for k in ("step", "id", "input_key", "seed")), "Unmatched trajectory")
            step = gated["step"]
            summary["groups"] += 1
            summary["identical_sequences"] += sum(a == b for a,b in zip(original["token_ids"], gated["token_ids"], strict=True))
            for field in fields:
                if first_difference[field] is None and original[field] != gated[field]:
                    first_difference[field] = step
            for label, row in (("previous", original), ("escape", gated)):
                draws = row["scores"]
                lost = [int(d["training_reward"]["strict_accepted"] and not d["training_reward"]["novelty_eligible"])
                        for d in draws]
                for i, d in enumerate(draws):
                    s = d["training_reward"]
                    if lost[i]:
                        outcome = ("recognized" if d["verification"].get("canonical_equal") is True
                                   or d["verification"].get("command_rules") else "unknown_membership")
                    elif s["novelty_reward"]:
                        outcome = "escape_with_novelty"
                    elif s["strict_accepted"]:
                        outcome = "escape_without_novelty"
                    else:
                        outcome = "typed_rejected" if d["verification"]["typed"] else "untyped"
                    # Removing an own correctness point lowers its relative return. Removing a
                    # sibling's point restores one seventh through the leave-one-out baseline.
                    change = -lost[i] + (sum(lost) - lost[i]) / (len(draws) - 1)
                    ungated = row["advantages"][i] - (change if label == "escape" else 0)
                    gated_advantage = ungated + change
                    # Use a tolerance so floating-point cancellation at a tied reward is neutral.
                    entered_positive = ungated <= 1e-12 and gated_advantage > 1e-12
                    shifts[label][outcome].update(draws=1, increases=int(change > 0),
                                                  decreases=int(change < 0), summed_change=change,
                                                  newly_positive=int(entered_positive))
            if step == 1:
                summary["first_group"] = dict(same_input_and_seed=True, same_sampled_tokens=original["token_ids"]==gated["token_ids"],
                                              original_gradient_norm=original["gradient_norm"], gated_gradient_norm=gated["gradient_norm"],
                                              original_kl=original["kl_sum"], gated_kl=gated["kl_sum"])
    summary["first_group_with_difference"] = first_difference
    for groups in shifts.values():
        for counts in groups.values():
            counts["mean_change"] = counts["summed_change"] / counts["draws"]
    summary["fixed_draw_rloo_advantage_change_by_outcome"] = shifts
    return summary


def publish_adapter(training, destination, report):
    expected = {"adapter/adapter_config.json": report["adapter_config_sha256"],
                "adapter/adapter_model.safetensors": report["adapter_sha256"],
                "report.json": replicate.digest(training/"report.json")}
    for name, digest in expected.items():
        check(replicate.digest(training/name) == digest, f"Trained adapter or report changed: {name}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp)/"publish"
            (stage/"adapter").mkdir(parents=True)
            for name in expected:
                shutil.copyfile(training/name, stage/name)
            stage.rename(destination)
    for name, digest in expected.items():
        check(replicate.digest(destination/name) == digest, f"Different adapter already published: {name}")
    return expected


def archive(training, reference_audit, audit, output, adapter):
    original, gated = (replicate.read(d/"report.json") for d in (REFERENCE, training))
    receipts = [replicate.read(p) for p in (reference_audit, audit)]
    for measured, native in zip((original, gated), receipts, strict=True):
        check(measured["complete"] and measured["groups"] == 706 and measured["draws"] == 5648 and native["native_replayed"],
              "Incomplete training or native replay")
        for field in ("adapter_sha256", "ledger_sha256", "ordered_inputs_sha256"):
            check(measured[field] == native[field], f"Native evidence points at a different trajectory: {field}")
    check(gated["settings"]["correctness_policy"] == receipts[1]["correctness_policy"] == "candis-escape",
          "Missing escape gate")
    for field in ("base_revision", "base_receipt_sha256", "ordered_inputs_sha256", "reference", "kl", "algorithm"):
        check(original[field] == gated[field], f"Unmatched model or training condition: {field}")
    architecture = [{k:v for k,v in report["info"].items() if k != "device"} for report in (original, gated)]
    check(architecture[0] == architecture[1], "Quantization, trainable parameters, or adapter targets differ")
    omit = {"output", "work", "base", "correctness_policy"}
    settings = [{k:v for k,v in report["settings"].items() if k not in omit} for report in (original, gated)]
    check(settings[0] == settings[1], "Training budgets, stochastic settings or optimizer differ")
    if output.exists():
        raise FileExistsError(f"Choose a new evidence directory: {output}")
    registered = replicate.read(ROOT/"evidence/v3.6/frontier/symmetric/protocol.json")
    sources = [p for p in registered["source_sha256"] if p in {
        "scripts/symmetric_rlvr.py", "scripts/replicate.py", "rl/equality_explorer/qlora_train.py",
        "rl/equality_explorer/qlora_oracle.py", "rl/equality_explorer/conservative_normalization.py",
        "rl/equality_explorer/train_mined.py"}]
    sources += ["rl/equality_explorer/open_novelty.py", "rl/equality_explorer/score_exclusion.py",
                "rl/equality_explorer/EqualityVerifier.java", "rl/equality_explorer/SemanticVerifier.java",
                "rl/equality_explorer/RewriteNormalizer.java", "scripts/audit_escape_training.py",
                "scripts/archive_escape_training.py"]
    hashes = {p:replicate.digest(ROOT/p) for p in sources}
    check(hashes["scripts/symmetric_rlvr.py"] == gated["trainer_sha256"], "Changed measured trainer")
    for key in sources:
        if key in registered["source_sha256"] and key != "scripts/symmetric_rlvr.py":
            check(hashes[key] == registered["source_sha256"][key], "Changed shared training or native code")
    files = publish_adapter(training, adapter, gated)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"evidence"
        train = stage/"training"
        train.mkdir(parents=True)
        shutil.copyfile(training/"report.json", train/"report.json")
        raw = (training/"training.jsonl").read_bytes()
        check(hashlib.sha256(raw).hexdigest() == gated["ledger_sha256"], "Training ledger changed")
        with (train/"training.jsonl.gz").open("wb") as dest, gzip.GzipFile(fileobj=dest, filename="", mode="wb", mtime=0) as writer:
            writer.write(raw)
        shutil.copyfile(reference_audit,stage/"previous-native.json")
        shutil.copyfile(audit,stage/"escape-native.json")
        write_json(stage/"paired-training.json", paired_trace(training))
        write_json(stage/"optimization.json", optimization_audit(training))
        write_json(stage/"protocol.json", dict(
            acgn_commit=replicate.read(ROOT/"deps/acgn.json")["commit"],
            verifier_build_sha256=replicate.digest(replicate.CLASSES.parent/"build.json"),
            normalizer_build_sha256=replicate.digest(replicate.NORMALIZER/"build.json"),
            software={name:version(name) for name in registered["software"]},
            device=gated["info"]["device"], reference_device=original["info"]["device"],
            training_scope=3, frozen_heldout_count=649,
            source_sha256=hashes, matched_settings=settings[0], common_base_receipt_sha256=gated["base_receipt_sha256"],
            reference_adapter_sha256=original["adapter_sha256"], escape_adapter_files=files,
            rule="If the native CanDis mismatch, distinct canonical digests and empty command rules are explicit, "
                 "keep the native correctness point. Otherwise assign zero. Every other training component is unchanged."))
        write_json(stage/"manifest.json", {str(p.relative_to(stage)):replicate.digest(p)
                                           for p in sorted(stage.rglob("*")) if p.is_file()})
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "reference-audit", "audit", "output", "adapter"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    archive(args.training, args.reference_audit, args.audit, args.output, args.adapter)
