"""Recount the archived matched-706 training trajectories with the Python standard library.

Uses saved verifier facts, normalized candidate digests, and train-only teacher exclusions.
The independent receipts record the fresh native verification and adapter byte checks.
"""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import random
import re


SEED = 7493
QWEN = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ACGN = "444c4079f8b67f2d4940ed660662fef755d70487"
UPDATES = 706
DRAWS = 8
HEX = re.compile(r"[0-9a-f]{64}")
LEX = re.compile(
    r'//[^\r\n]*|--[^\r\n]*|/\*[\s\S]*?\*/|"(?:[^"\\\r\n]|\\.)*"|[A-Za-z_$][\w$]*|'
    r'0x[0-9a-fA-F_]+|0b[01_]+|[0-9][0-9_]*|>>>|<=>|->|<<|>>|<:|:>|<=|>=|\+\+|&&|\|\||=>|=<|::|\S'
)
SLOT = re.compile(r"[SFV][0-9]+")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def close(actual, expected, label, *, rel_tol=1e-9, abs_tol=1e-9):
    if not math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hash_value(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def rows(path, expected_sha):
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    equal(digest(data), expected_sha, f"uncompressed {path.name}")
    return [json.loads(line) for line in data.splitlines()]


def input_rows(repo, name):
    directory = repo / "replication"
    expected = read(directory / "inputs.json")[name]["sha256"]
    return rows(directory / "inputs" / (name + ".gz"), expected)


def sampling_seed(*parts):
    identity = ":".join(map(str, (SEED, *parts))).encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:8], "little") % 2**63


def stage(bundle, repo, arm):
    directory = bundle / "training" / arm
    report = read(directory / "report.json")
    audit_name = "sft" if arm == "sft" else "training-" + arm
    audit = read(bundle / "independent" / (audit_name + ".json"))
    protocol = read(bundle / "provenance/protocol.json")
    recipe = bundle / "provenance/recipe.json"
    equal(digest(recipe.read_bytes()), protocol["sha256"]["recipe.json"], "training recipe")
    equal(digest((repo / "replication/inputs.json").read_bytes()), read(recipe)["input_manifest_sha256"], "input manifest")
    equal(report["trainer_sha256"], protocol["sha256"]["rl/equality_explorer/qlora_train.py"], "trainer revision")
    equal(audit["programme_sha256"], digest((bundle / "auditors/audit_matched.py").read_bytes()), "native audit code")
    kind = "sft" if arm == "sft" else "rl"
    settings = report["settings"]
    equal((report["complete"], report["stage"], settings["stage"]), (True, kind, kind), arm)
    equal((report["base_revision"], settings["revision"]), (QWEN, QWEN), "base revision")
    base = repo / "replication/qwen3.5-4b.json"
    equal(report["base_receipt_sha256"], digest(base.read_bytes()), "base receipt")
    base_files = {item["path"]: item["sha256"] for item in read(base)["files"]}
    equal(report["base_config_sha256"], base_files["config.json"], "base configuration")
    for key, value in {"seed": SEED, "rank": 16, "samples": DRAWS, "temperature": 0.8,
                       "max_new_tokens": 96, "max_length": 2048}.items():
        equal(settings[key], value, key)
    config = directory / "adapter_config.json"
    equal(report["adapter_config_sha256"], digest(config.read_bytes()), "adapter configuration")
    lora = read(config)
    equal((lora["r"], lora["lora_alpha"], lora["lora_dropout"]), (16, 32, 0), "LoRA settings")
    equal(report["info"]["trainable_parameters"], 21233664, "trainable parameters")
    equal(report["info"]["quantization"], "bitsandbytes NF4, double quantization, BF16 compute", "quantization")
    require(hash_value(report["adapter_sha256"]), "invalid adapter digest")
    equal(audit["acgn_commit"], ACGN, "verifier revision")
    equal(audit["seed"], SEED, "audited seed")
    for key in ("ledger_sha256", "adapter_sha256"):
        equal(report[key], audit[key], "independent " + key)
    groups = rows(directory / "training.jsonl.gz", report["ledger_sha256"])
    return report, audit, groups


def source_identity(row):
    slots = defaultdict(dict)
    result = []
    for token in LEX.findall(row["context"] + " " + row["source"]):
        if token.startswith(("//", "--", "/*")):
            continue
        if SLOT.fullmatch(token):
            prefix = token[0]
            names = slots[prefix]
            token = prefix + str(names.setdefault(token, len(names)))
        result.append(token)
    return tuple(result)


def replay_sft(bundle, repo):
    """Check the teacher schedule, optimization updates and two adapter identity receipts."""
    report, audit, groups = stage(bundle, repo, "sft")
    settings = report["settings"]
    equal((settings["steps"], settings["batch"], settings["microbatch"], settings["lr"]),
          (256, 4, 2, 1e-4), "SFT recipe")
    equal((settings["adapter"], report.get("parent_adapter_sha256")), (None, None), "SFT lineage")
    data_name = "cohort/dataset/examples.jsonl"
    manifest = read(repo / "replication/inputs.json")
    equal(report["dataset_sha256"], manifest[data_name]["sha256"], "SFT corpus")
    unique = {}
    for row in input_rows(repo, data_name):
        if row["split"] == "train":
            unique.setdefault(source_identity(row), row)
    by_origin = defaultdict(list)
    for row in unique.values():
        by_origin[row["origin"]].append(row)
    rng = random.Random(sampling_seed("qlora", "sft"))
    for pool in by_origin.values():
        rng.shuffle(pool)
    schedule = [pool[i] for i in range(max(map(len, by_origin.values())))
                for pool in by_origin.values() if i < len(pool)][:1024]
    ids = [row["id"] for row in schedule]
    equal((len(set(ids)), len(groups)), (1024, 256), "SFT schedule size")
    losses = []
    tokens = 0
    for i, group in enumerate(groups):
        equal((group["step"], group["ids"]), (i + 1, ids[4*i:4*i + 4]), "SFT schedule")
        require(math.isfinite(group["gradient_norm"]) and group["gradient_norm"] > 0, "SFT gradient")
        require(group["target_tokens"] > 0 and math.isfinite(group["completion_token_nll"]), "SFT loss")
        tokens += group["target_tokens"]
        losses.append(group["completion_token_nll"])
    equal((report["samples"], report["updates"], report["target_tokens"]), (len(ids), len(groups), tokens), "SFT totals")
    equal(report["origin_counts"], dict(Counter(row["origin"] for row in schedule)), "SFT origins")
    close(report["first_16_mean_nll"], sum(losses[:16])/16, "first SFT losses")
    close(report["final_16_mean_nll"], sum(losses[-16:])/16, "final SFT losses")
    equal((audit["train_examples"], audit["updates"]), (len(ids), len(groups)), "independent SFT totals")
    return {"updates": len(groups), "train_examples": len(ids), "target_tokens": tokens,
            "adapter_sha256": report["adapter_sha256"], "ledger_sha256": report["ledger_sha256"]}


def draw_reward(score, reference, seen, novel, scale):
    verdict = score["verification"]
    recorded = score["training_reward"]
    typed = verdict["typed"]
    require(type(typed) is bool and type(verdict["accepted"]) is bool, "invalid verdict flags")
    status = verdict["status"]
    require(status not in {"WORKER_ERROR", "TIMEOUT", "CANONICAL_ERROR", "MODULE_ERROR",
                           "SOLVER_ERROR", "REWARDER_ERROR", "INVALID_SOURCE"}, "failed scope-3 verifier")
    source_ast, candidate_ast = (verdict.get(k) for k in ("source_ast_sha256", "candidate_ast_sha256"))
    accepted = (status == "BOUNDED_EQUIVALENT" and typed and verdict.get("rewarder_score") == 1
                and verdict.get("positive_sat") is True and verdict.get("negative_sat") is True
                and verdict.get("counterexample") is False and verdict.get("solver") == "sat4j"
                and all(verdict.get(k) == 3 for k in ("scope", "bitwidth", "maxseq"))
                and hash_value(source_ast) and hash_value(candidate_ast) and source_ast != candidate_ast)
    equal(verdict["accepted"], accepted, "scope-3 acceptance")
    syntax = 0.1 if typed or status == "TYPE_ERROR" else 0.0
    equal(verdict["syntax_reward"], syntax, "native syntax")
    equal(verdict["correctness_reward"], int(accepted), "native correctness")
    close(verdict["reward"], syntax + int(accepted), "native reward")
    if typed:
        equal(source_ast, reference["source_ast_sha256"], "typed source AST")
        require(hash_value(candidate_ast), "typed candidate AST")
        equal(recorded["normalized_source_sha256"], reference["normalized_source_sha256"], "normalized source")
        key = recorded["normalized_candidate_sha256"]
        require(hash_value(key), "normalized candidate digest")
        kind = "normalized_ast"
    else:
        kind = "rendered_text"
        key = digest(score["candidate"].encode())
    prior = seen[(kind, key)]
    seen[(kind, key)] += 1
    repeated = typed and prior > 0
    penalty = -min(2.0, scale * (2.0 - 1.0 / prior)) if repeated else 0.0
    left, right = (verdict.get(k) for k in ("source_canonical", "candidate_canonical"))
    mismatch = verdict.get("canonical_equal") is False
    different = hash_value(left) and hash_value(right) and left != right
    no_rules = verdict.get("command_rules") == []
    eligible = accepted and mismatch and different and no_rules
    reason = "outside_candis_check_failed"
    if eligible:
        if key == reference["normalized_source_sha256"]:
            reason = "normalized_input"
        elif key in reference["normalized_teacher_sha256"]:
            reason = "normalized_teacher"
        elif key in novel:
            reason = "normalized_repeat"
        elif recorded.get("unresolved_normalization"):
            reason = "unresolved_normalization"
        else:
            novel.add(key)
            reason = "first_normalized_nonteacher"
    bonus = 2.0 if reason == "first_normalized_nonteacher" else 0.0
    untyped_penalty = 0.0 if typed else -1.0
    total = syntax + int(accepted) + bonus + penalty + untyped_penalty
    metadata = {"repeat_key_kind": kind, "repeat_key_sha256": key, "prior_occurrences": prior,
                "strict_accepted": accepted, "canonical_explicitly_false": mismatch,
                "different_canonical_digests": different, "command_rules_explicitly_empty": no_rules,
                "novelty_eligible": eligible, "novelty_decision": reason}
    components = {"syntax_reward": syntax, "correctness_reward": int(accepted), "novelty_reward": bonus,
                  "repeat_reward": penalty, "untyped_reward": untyped_penalty, "repeat_scale": scale, "reward": total}
    for key, value in metadata.items():
        equal(recorded[key], value, key)
    for key, value in components.items():
        close(recorded[key], value, key)
    close(score["reward"], total, "total draw reward")
    return total, typed, repeated, accepted


def replay_training(bundle, repo, arm):
    """Rebuild per-draw training rewards, full controller trajectories and optimizer-step counts."""
    require(arm in ("direct", "sft_rlvr"), "unknown RLVR arm")
    report, audit, groups = stage(bundle, repo, arm)
    equal(audit["arm"], arm, "audited arm")
    settings = report["settings"]
    equal((settings["steps"], settings["microbatch"], settings["lr"]), (UPDATES, 1, 1e-6), "RLVR recipe")
    equal((settings["from_base"], settings["adapter"] is None), (arm == "direct", arm == "direct"), "initialization")
    parent = None
    if arm == "sft_rlvr":
        parent = read(bundle / "training/sft/report.json")["adapter_sha256"]
        equal(read(bundle / "independent/sft.json")["adapter_sha256"], parent, "SFT parent receipt")
    equal((report.get("parent_adapter_sha256"), audit["parent_adapter_sha256"]), (parent, parent), "RLVR lineage")
    equal(audit["base_revision"], QWEN, "independent base")
    schedule = input_rows(repo, "schedules/train.jsonl")
    exclusions = input_rows(repo, "cohort/blind/selected-reward-exclusions.jsonl")
    references = {item["input_key"]: item for item in exclusions}
    keys = {item["input_key"] for item in schedule}
    equal((len(keys), len(schedule), len(groups), len(exclusions)), (UPDATES,) * 4, "RLVR schedule size")
    equal(set(references), keys, "training exclusion coverage")
    counts = Counter()
    scale, baseline = 1.0, 0.0
    for step, (row, group) in enumerate(zip(schedule, groups), 1):
        expected_seed = sampling_seed("qlora-rlvr", step, row["id"])
        equal(row["sampling_seed"], expected_seed, "schedule seed")
        equal((group["step"], group["id"], group["input_key"], group["seed"]),
              (step, row["id"], row["input_key"], expected_seed), "RLVR input")
        fields = ("scores", "rewards", "advantages", "token_ids", "stopped",
                  "sampled_logprob_sums", "replayed_logprob_sums")
        require(all(len(group[field]) == DRAWS for field in fields), f"group {step}: draw budget")
        require(all(1 <= len(ids) <= 96 for ids in group["token_ids"]), f"group {step}: token length")
        require(all(math.isfinite(x) for key in ("sampled_logprob_sums", "replayed_logprob_sums")
                    for x in group[key]), f"group {step}: nonfinite log probability")
        close(group["baseline"], baseline, f"group {step}: prior baseline")
        require(math.isfinite(group["gradient_norm"]) and group["gradient_norm"] > 0, f"group {step}: gradient")
        seen, novel = Counter(), set()
        rewards = []
        typed = repeats = verified = 0
        for i, score in enumerate(group["scores"]):
            try:
                total, well_typed, repeated, accepted = draw_reward(score, references[row["input_key"]], seen, novel, scale)
                close(group["rewards"][i], total, "group reward")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{arm} group {step}, draw {i+1}: {exc}") from exc
            rewards.append(total)
            typed += well_typed
            repeats += repeated
            verified += accepted
        for i, recorded in enumerate(group["advantages"]):
            close(recorded, sum(r - baseline for r in rewards[i:]), f"group {step}: return-to-go")
        loss = sum(-lp * ad for lp, ad in zip(group["replayed_logprob_sums"], group["advantages"])) / DRAWS
        close(group["policy_loss"], loss, f"group {step}: gradient objective", rel_tol=4e-5, abs_tol=1e-4)
        controller = group["controller"]
        equal((controller["typed_draws"], controller["typed_repeats"]), (typed, repeats), "controller draws")
        close(controller["repeat_scale"], scale, "previous repeat scale")
        if typed:
            scale = min(2.0, max(0.5, scale + 0.25 * (repeats/typed - 0.5)))
        close(controller["next_repeat_scale"], scale, "next repeat scale")
        baseline = 0.9 * baseline + 0.1 * sum(rewards)/DRAWS
        counts.update(updates=1, draws=DRAWS, typed=typed, untyped=DRAWS-typed, typed_repeats=repeats,
                      verified=verified, discoveries=len(novel),
                      native_candidate_checks=len({s["candidate"] for s in group["scores"]}))
    for key, value in counts.items():
        equal(audit[key], value, "independent " + key)
    for key in ("draws", "typed", "updates", "discoveries", "verified"):
        equal(report[key], counts[key], "primary " + key)
    equal((audit["nonzero_updates"], audit["inputs"]), (UPDATES, UPDATES), "nonzero updates")
    close(audit["terminal_repeat_scale"], scale, "final repeat scale")
    return {**counts, "terminal_repeat_scale": scale, "adapter_sha256": report["adapter_sha256"],
            "parent_adapter_sha256": parent, "ledger_sha256": report["ledger_sha256"]}
