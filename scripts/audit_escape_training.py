"""Replay the two training reward policies on the same completions and optionally recheck live SAT/CanDis."""
import argparse
from collections import Counter
from contextlib import nullcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replicate
from scripts.symmetric_rlvr import rloo, score_group
from rl.equality_explorer.open_novelty import classify
from rl.equality_explorer.qlora_oracle import TrainingOracle


PROOF_FIELDS = ("status", "typed", "accepted", "syntax_reward", "correctness_reward",
                "canonical_equal", "canonical_status", "command_rules", "source_canonical", "candidate_canonical",
                "source_ast_sha256", "candidate_ast_sha256", "positive_sat", "negative_sat", "counterexample",
                "rewarder_score", "solver", "scope", "bitwidth", "maxseq")
OTHER_REWARDS = ("syntax_reward", "novelty_reward", "repeat_reward", "untyped_reward")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def proof(draw):
    verdict = draw["verification"]
    return {k: verdict.get(k) for k in PROOF_FIELDS}


def follow_lines(stream, groups):
    """Read complete JSONL records only. The final receipt authenticates this prefix."""
    for _ in range(groups):
        offset = stream.tell()
        deadline = time.monotonic() + 900
        while True:
            raw = stream.readline()
            if raw.endswith(b"\n"):
                yield raw
                break
            if time.monotonic() >= deadline:
                raise TimeoutError("No complete training group appeared within 15 minutes")
            stream.seek(offset)
            time.sleep(2)


def run(training, work, native=False, follow=False):
    report = replicate.read(training / "report.json")
    check(report["complete"] or follow, "Incomplete training")
    policy = report["settings"].get("correctness_policy", "all-verified")
    check(policy in ("candis-escape", "all-verified"), "Unknown policy")
    replicate.prepare(work)
    schedule = [json.loads(s) for s in (work / "schedules/train.jsonl").read_bytes().splitlines()]
    heldout = {json.loads(s)["input_key"] for s in (work / "schedules/heldout.jsonl").read_bytes().splitlines()}
    train_keys = [r["input_key"] for r in schedule]
    check(len(train_keys) == len(set(train_keys)) == 706 and not heldout.intersection(train_keys),
          "Training roster changed or overlaps held-out inputs")
    schedule_bytes = json.dumps(train_keys, separators=(",", ":")).encode()
    check(hashlib.sha256(schedule_bytes).hexdigest() == report["ordered_inputs_sha256"], "Changed input order")
    ledger = training / "training.jsonl"
    if not ledger.is_file():
        ledger = training / "training.jsonl.gz"
    check(not follow or ledger.suffix != ".gz", "Follow mode needs an uncompressed live training ledger")
    reader = gzip.open if ledger.suffix == ".gz" else open
    native_oracle = (TrainingOracle(work / "cohort", replicate.CLASSES, replicate.RELEASE,
                                    replicate.NORMALIZER, replicate.SEMANTIC) if native else nullcontext())
    totals = {origin: Counter() for origin in ("all", "alloy4fun", "synthetic")}
    hash_ledger = hashlib.sha256()
    hash_proofs = hashlib.sha256()
    with reader(ledger, "rb") as stream, native_oracle as oracle:
        lines = follow_lines(stream, len(schedule)) if follow else stream
        for step, (line, inp) in enumerate(zip(lines, schedule, strict=True), 1):
            hash_ledger.update(line)
            row = json.loads(line)
            check((row["step"], row["id"], row["seed"], row["input_key"]) ==
                  (step, inp["id"], inp["sampling_seed"], inp["input_key"]), "Group schedule mismatch")
            scores = row["scores"]
            check(len(scores) == len(row["rewards"]) == len(row["advantages"]) == len(row["token_ids"]) == 8,
                  "Group size changed")
            if native:
                fresh, controller = score_group(oracle, inp, [d["candidate"] for d in scores], policy)
                check(controller == row["controller"], f"Adaptive controller changed at {step}")
                for old, new in zip(scores, fresh, strict=True):
                    check(proof(old) == proof(new), f"Native proof differs at step {step}")
                    check(old["training_reward"] == new["training_reward"], f"Native training rewards differ at {step}")
            group = Counter(groups=1, draws=len(scores), typed_repeats=row["controller"]["typed_repeats"])
            with_gate, without_gate, new_keys = [], [], set()
            for i, draw in enumerate(scores):
                v, s = draw["verification"], draw["training_reward"]
                facts = classify(v, 0.)
                check(all(facts[k] == s[k] for k in ("strict_accepted", "canonical_explicitly_false",
                            "different_canonical_digests", "command_rules_explicitly_empty", "novelty_eligible")),
                      "Stored gate inputs differ from the verifier evidence")
                correct = v["correctness_reward"]
                # Derive the expected training gate directly from the raw proof fields.
                escaped = facts["strict_accepted"] and facts["canonical_explicitly_false"] and (
                    facts["different_canonical_digests"] and facts["command_rules_explicitly_empty"])
                recognized = facts["strict_accepted"] and (v.get("canonical_equal") is True or
                              (isinstance(v.get("command_rules"), list) and bool(v["command_rules"])))
                capped = correct if escaped else 0.
                if policy == "candis-escape":
                    reason = ("unverified" if not correct else "outside_candis" if escaped else
                              "recognized_by_candis" if recognized else "unknown_membership")
                    check(s["correctness_gate"] == reason, "CanDis gate classification changed")
                check(s["correctness_reward"] == (capped if policy == "candis-escape" else correct),
                      "Incorrect applied correctness component")
                check(s["syntax_reward"] == v["syntax_reward"], "Changed syntax reward")
                pieces = [s[k] for k in OTHER_REWARDS]
                with_gate.append(math.fsum([capped, *pieces]))
                without_gate.append(math.fsum([correct, *pieces]))
                expected = with_gate[-1] if policy == "candis-escape" else without_gate[-1]
                check(all(close(expected, value) for value in (s["reward"], draw["reward"], row["rewards"][i])),
                      "Applied reward total changed")
                proof_line = [row["input_key"], draw["candidate"], proof(draw), s["normalized_candidate_sha256"]
                              if v["typed"] else None, [s[k] for k in (*OTHER_REWARDS, "correctness_reward")]]
                hash_proofs.update((json.dumps(proof_line, sort_keys=True) + "\n").encode())
                group.update(typed=int(v["typed"]), correct_all_verified=int(correct), correct_if_gated=int(capped),
                             correct_applied=int(s["correctness_reward"]), known_correctness_removed=int(recognized),
                             unknown_correctness_removed=int(correct and not recognized and not escaped),
                             correctness_on_normalized_copy_if_gated=int(escaped and s["novelty_decision"]=="normalized_input"),
                             correctness_on_teacher_if_gated=int(escaped and s["novelty_decision"]=="normalized_teacher"))
                if s["novelty_reward"]:
                    check(escaped and not s.get("unresolved_normalization"), "Invalid training novelty")
                    new_keys.add(s["normalized_candidate_sha256"])
            check(len(new_keys) == row["distinct_new_keys"] and
                  close(sum(d["training_reward"]["novelty_reward"] for d in scores), 2*len(new_keys)),
                  "Distinct training novelty differs")
            a, b = rloo(without_gate), rloo(with_gate)
            applied = b if policy == "candis-escape" else a
            check(all(close(x,y) for x,y in zip(applied, row["advantages"], strict=True)), "RLOO replay failed")
            changed = sum(not close(x,y) for x,y in zip(a,b,strict=True))
            group.update(distinct_novel_pairs=len(new_keys), groups_with_novel_pair=int(bool(new_keys)),
                         advantages_changed_by_gate=changed, groups_with_advantage_change=int(changed>0),
                         groups_with_known_positive=int(group["known_correctness_removed"]>0),
                         nonzero_updates=int(row["gradient_norm"]>0))
            for origin in ("all", inp["origin"]):
                totals[origin].update(group)
            if native and (step == 1 or step % 100 == 0):
                print(f"Native training replay {step}/{len(schedule)}", flush=True)
    if follow:
        deadline = time.monotonic() + 900
        while not report["complete"] and time.monotonic() < deadline:
            time.sleep(2)
            try:
                report = replicate.read(training / "report.json")
            except json.JSONDecodeError:
                continue
        check(replicate.digest(ledger) == hash_ledger.hexdigest(), "A live training group was replaced during replay")
    check(report["complete"] and report["groups"] == 706 and report["draws"] == 5648, "Incomplete final receipt")
    check(hash_ledger.hexdigest() == report["ledger_sha256"], "Changed training ledger")
    for key, field in (("typed","typed"), ("typed_repeats","typed_repeats"), ("correct_all_verified","verified"),
                      ("distinct_novel_pairs","discoveries"), ("nonzero_updates","updates")):
        check(totals["all"][key] == report[field], f"Report disagrees on {field}")
    return dict(complete=True, dataset="train", correctness_policy=policy, ledger_sha256=hash_ledger.hexdigest(),
                adapter_sha256=report["adapter_sha256"], ordered_inputs_sha256=report["ordered_inputs_sha256"],
                source_schedule_sha256=replicate.digest(work/"schedules/train.jsonl"),
                native_replayed=native, proof_and_component_sha256=hash_proofs.hexdigest(), by_origin=totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--native", action="store_true", help="Rescore all sampled texts in fresh frozen JVMs.")
    cli.add_argument("--follow", action="store_true", help="Tail a running trainer and require its completed, matching receipt.")
    args = cli.parse_args()
    result = run(args.training, args.work, args.native, args.follow)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
