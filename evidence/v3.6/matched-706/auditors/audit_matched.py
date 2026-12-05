#!/usr/bin/env python3
"""Audit the four matched Qwen arms against the archived experiments' inputs and fresh v3.6 workers.

Run with the experiment Python. The public artifact supplies only the solver, normalizer,
tokenizer vocabulary and source-mutation grammar. Rewards, selection and metrics are
reconstructed here independently. Output is JSON and no model is loaded.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import mean
import subprocess
import sys
import tempfile
from types import SimpleNamespace

FROZEN = "444c4079f8b67f2d4940ed660662fef755d70487"
QWEN = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
HEX = re.compile(r"[a-f0-9]{64}")
ARMS = ("uniform", "untuned", "direct", "sft_rlvr")
CRITICAL = (
    "typed",
    "accepted",
    "status",
    "syntax_reward",
    "correctness_reward",
    "reward",
    "scope",
    "bitwidth",
    "maxseq",
    "source_ast_sha256",
    "candidate_ast_sha256",
    "solver",
    "positive_sat",
    "negative_sat",
    "counterexample",
    "rewarder_score",
    "canonical_equal",
    "command_rules",
    "source_canonical",
    "candidate_canonical",
    "canonical_status",
)


def ensure(value, message):
    if not value:
        raise ValueError(message)


def eq(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}; got {actual!r}")


def close(actual, expected, label):
    ensure(
        math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-8, abs_tol=2e-8),
        f"{label}: expected {expected}, got {actual}",
    )


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def seed(*parts):
    data = ":".join(str(v) for v in (7493, *parts))
    return int.from_bytes(hashlib.sha256(data.encode()).digest()[:8], "little") % 2**63


def scoped(v, scope):
    return (
        v.get("scope") == scope
        and v.get("bitwidth") == (3 if scope == 3 else 4)
        and v.get("maxseq") == scope
        and (
            v.get("status") == "BOUNDED_EQUIVALENT"
            and v.get("positive_sat") is True
            and v.get("negative_sat") is True
            and v.get("counterexample") is False
            and v.get("solver") == "sat4j"
        )
    )


def outside(v):
    a, b = (v.get(k) for k in ("source_canonical", "candidate_canonical"))
    return bool(
        v.get("canonical_equal") is False
        and v.get("command_rules") == []
        and a != b
        and all(isinstance(x, str) and HEX.fullmatch(x) for x in (a, b))
    )


def check_scope3(v):
    ensure(
        v["status"]
        not in {
            "TIMEOUT",
            "WORKER_ERROR",
            "MODULE_ERROR",
            "SOLVER_ERROR",
            "REWARDER_ERROR",
            "INVALID_SOURCE",
            "CANONICAL_ERROR",
        },
        f"unresolved native worker {v}",
    )
    ensure(
        isinstance(v["typed"], bool) and isinstance(v["accepted"], bool), "invalid verdict flags"
    )
    eq(v["syntax_reward"], 0.1 if v["typed"] or v["status"] == "TYPE_ERROR" else 0.0, "syntax")
    eq(v["correctness_reward"], int(v["accepted"]), "correctness")
    close(v["reward"], v["syntax_reward"] + int(v["accepted"]), "native reward")
    if v["accepted"]:
        ensure(
            scoped(v, 3) and v["typed"] and v["rewarder_score"] == 1,
            f"incomplete bounded evidence: {v}",
        )
        a, b = (v.get(k) for k in ("source_ast_sha256", "candidate_ast_sha256"))
        ensure(
            a != b and all(isinstance(x, str) and HEX.fullmatch(x) for x in (a, b)),
            "accepted AST copy",
        )


class Native(ExitStack):
    def __init__(self, repo):
        super().__init__()
        from rl.equality_explorer.verifier import Verifier
        from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
        from rl.equality_explorer.score_exclusion import checked_native
        from rl.equality_explorer.verifier_build import verify_build

        self.release = repo / ".deps/acgn-v3.6"
        self.summary = verify_build(
            repo / "build/verifier/classes", repo / "build/normalizer", self.release
        )
        self.norm = self.enter_context(RewriteNormalizer(repo / "build/normalizer", self.release))
        self.verifier = self.enter_context(
            Verifier(repo / "build/verifier/classes", self.release, timeout=60)
        )
        self.checked = checked_native
        self.semantic = repo / "build/semantic/classes"
        self.counters = Counter()

    @lru_cache(maxsize=2048)
    def verified(self, ctx, src, candidate):
        self.counters["native_candidate_checks"] += 1
        v = self.checked(self.verifier, dict(context=ctx, source=src), candidate, self.semantic)
        check_scope3(v)
        return v

    @lru_cache(maxsize=4096)
    def normalized(self, ctx, text):
        return self.norm.normalize(ctx, text)


def inputs(work, repo):
    manifest = read(repo / "replication/inputs.json")
    for name, row in manifest.items():
        eq(sha(work / name), row["sha256"], name)
    recipe = read(work / "recipe.json")
    eq(recipe["acgn_commit"], FROZEN, "v3.6")
    eq(recipe["base_receipt_sha256"], sha(repo / "replication/qwen3.5-4b.json"), "base receipt")
    eq(recipe["input_manifest_sha256"], sha(repo / "replication/inputs.json"), "input manifest")
    eq(recipe["draws_per_input"], 8, "group size")
    eq(recipe["seed"], 7493, "seed")
    protocol_path = work / "evidence/protocol.json"
    if protocol_path.is_file():
        protocol = read(protocol_path)
        eq(
            (recipe["sft_steps"], recipe["rlvr_steps"], recipe["heldout_inputs"]),
            (
                protocol["sft"]["steps"],
                protocol["rlvr"]["updates_per_path"],
                protocol["evaluation"]["inputs"],
            ),
            "protocol budgets",
        )
        eq(
            recipe["draws_per_input"] * recipe["heldout_inputs"],
            protocol["evaluation"]["draws_per_arm"],
            "protocol draws",
        )
    return recipe


def profile(path, stage, repo, recipe):
    report = read(path / "report.json")
    eq(report["stage"], stage, "stage")
    eq(report["complete"], True, "complete")
    eq(report["base_revision"], QWEN, "base revision")
    eq(report["base_receipt_sha256"], recipe["base_receipt_sha256"], "base receipt")
    eq(report["trainer_sha256"], sha(repo / "rl/equality_explorer/qlora_train.py"), "trainer hash")
    eq(report["settings"]["revision"], QWEN, "Qwen revision")
    for k, v in dict(
        seed=7493, rank=16, temperature=0.8, max_new_tokens=96, max_length=2048, samples=8
    ).items():
        eq(report["settings"][k], v, k)
    eq(
        report["info"]["quantization"],
        "bitsandbytes NF4, double quantization, BF16 compute",
        "quantization",
    )
    ledger = path / ("candidates.jsonl" if stage == "evaluate" else "training.jsonl")
    eq(sha(ledger), report["ledger_sha256"], "stage ledger digest")
    if stage != "evaluate":
        eq(
            sha(path / "adapter/adapter_model.safetensors"),
            report["adapter_sha256"],
            "adapter weights",
        )
        eq(
            sha(path / "adapter/adapter_config.json"),
            report["adapter_config_sha256"],
            "adapter config",
        )
        cfg = read(path / "adapter/adapter_config.json")
        eq((cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"]), (16, 32, 0.0), "LoRA")
        eq(report["info"]["trainable_parameters"], 21233664, "LoRA parameters")
    return report, rows(ledger)


class Decoder:
    def __init__(self, report, repo):
        from tokenizers import Tokenizer

        base = Path(os.environ.get("ACGN4B_AUDIT_BASE") or report["settings"]["base"])
        receipt = {
            r["path"]: r["sha256"] for r in read(repo / "replication/qwen3.5-4b.json")["files"]
        }
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            eq(sha(base / name), receipt[name], name)
        self.tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
        token_eos = self.tokenizer.token_to_id(read(base / "tokenizer_config.json")["eos_token"])
        eq(token_eos, report["info"]["eos_token_id"], "tokenizer EOS")
        self.stop = {read(base / "config.json")["text_config"]["eos_token_id"], token_eos}

    def check(self, group, expected):
        eq(
            (len(expected), len(group["stopped"]), len(group["token_ids"])),
            (8, 8, 8),
            "generation group size",
        )
        for text, stopped, ids in zip(expected, group["stopped"], group["token_ids"], strict=True):
            ensure(
                1 <= len(ids) <= 96 and not self.stop.intersection(ids[:-1]),
                "bad completion length or interior EOS",
            )
            eq(stopped, ids[-1] in self.stop, "reported EOS")
            ensure(stopped or len(ids) == 96, "premature cutoff")
            eq(
                self.tokenizer.decode(
                    ids[:-1] if stopped else ids, skip_special_tokens=False
                ).strip(),
                text,
                "decoded completion",
            )


def teacher_surfaces(work, sched, split):
    from rl.equality_explorer.data import alpha_key

    teachers = defaultdict(set)
    keys = {r["input_key"] for r in sched}
    for r in rows(work / "cohort/dataset/examples.jsonl"):
        if r["split"] == split:
            key = digest(alpha_key(r["context"] + " " + r["source"]))
            if key in keys:
                teachers[key].add(r["target"])
    eq(teachers.keys(), keys, "teacher coverage")
    return teachers


def sft(work, repo, recipe):
    report, groups = profile(work / "training/sft", "sft", repo, recipe)
    n = recipe["sft_steps"]
    eq((len(groups), report["updates"], report["samples"]), (n, n, 4 * n), "SFT updates")
    eq(
        (report["settings"]["lr"], report["settings"]["microbatch"], report["settings"]["batch"]),
        (1e-4, 2, 4),
        "SFT optimizer",
    )
    all_data = rows(work / "cohort/dataset/examples.jsonl")
    # Rebuild the documented balanced train-only SFT schedule. The duplicate-by-key
    # selection and seed are checked against the actual SFT updates and held-out split.
    from rl.equality_explorer.qlora_oracle import sft_rows

    schedule = sft_rows(work / "cohort/dataset/examples.jsonl", 4 * n)
    ids = [i for g in groups for i in g["ids"]]
    eq(ids, [r["id"] for r in schedule], "SFT source order")
    ensure(
        len(set(ids)) == len(ids)
        and set(ids) <= {r["id"] for r in all_data if r["split"] == "train"},
        "SFT split",
    )
    for i, d in enumerate(groups, 1):
        eq(d["step"], i, "SFT step")
        ensure(
            len(d["ids"]) == 4
            and d["target_tokens"] > 0
            and d["gradient_norm"] > 0
            and math.isfinite(d["gradient_norm"])
            and math.isfinite(d["completion_token_nll"]),
            "invalid SFT group",
        )
    eq(report["dataset_sha256"], sha(work / "cohort/dataset/examples.jsonl"), "SFT dataset hash")
    ensure("parent_adapter_sha256" not in report, "SFT parent")
    return dict(
        updates=n,
        train_examples=4 * n,
        adapter_sha256=report["adapter_sha256"],
        ledger_sha256=report["ledger_sha256"],
    )


def normalized_pair(native, row, candidate, v):
    verdict = native.verified(row["context"], row["source"], candidate)
    eq(
        {k: v.get(k) for k in CRITICAL},
        {k: verdict.get(k) for k in CRITICAL},
        f"native verdict at {row['id']}",
    )
    if not v["typed"]:
        return None, False
    norm = native.normalized(row["context"], candidate)
    eq(norm["ast_sha256"], v["candidate_ast_sha256"], "candidate AST")
    return norm["normalized_sha256"], bool(norm.get("unresolved_obligations"))


def training(arm, work, repo, recipe, native):
    path = work / "training" / arm
    report, groups = profile(path, "rl", repo, recipe)
    n = recipe["rlvr_steps"]
    eq((len(groups), report["settings"]["steps"]), (n, n), "RLVR training count")
    eq((report["settings"]["lr"], report["settings"]["microbatch"]), (1e-6, 1), "RLVR optimizer")
    eq(report["settings"]["from_base"], arm == "direct", "RLVR parent kind")
    lineage = (
        None if arm == "direct" else sha(work / "training/sft/adapter/adapter_model.safetensors")
    )
    eq(report.get("parent_adapter_sha256"), lineage, "RLVR adapter lineage")
    schedule = rows(work / "schedules/train.jsonl")[:n]
    decoder = Decoder(report, repo)
    teachers = teacher_surfaces(work, schedule, "train")
    refs = {r["input_key"]: r for r in rows(work / "cohort/blind/selected-reward-exclusions.jsonl")}
    eq(len({r["input_key"] for r in schedule}), n, "unique scheduled training inputs")
    scale, baseline = 1.0, 0.0
    counts = Counter()
    for i, (row, g) in enumerate(zip(schedule, groups, strict=True), 1):
        key = row["input_key"]
        ref = refs[key]
        seen = Counter()
        novel = set()
        decoder.check(g, [s["candidate"] for s in g["scores"]])
        src = native.normalized(row["context"], row["source"])
        eq(
            (src["ast_sha256"], src["normalized_sha256"]),
            (ref["source_ast_sha256"], ref["normalized_source_sha256"]),
            "training source registry",
        )
        normalized_teachers = [native.normalized(row["context"], t) for t in sorted(teachers[key])]
        ensure(
            not src.get("unresolved_obligations")
            and all(not t.get("unresolved_obligations") for t in normalized_teachers),
            "training reference unresolved",
        )
        eq(
            sorted({t["normalized_sha256"] for t in normalized_teachers}),
            ref["normalized_teacher_sha256"],
            "training teacher registry",
        )
        eq(
            (g["step"], g["id"], g["input_key"], g["seed"]),
            (i, row["id"], key, row["sampling_seed"]),
            "training schedule",
        )
        eq(row["sampling_seed"], seed("qlora-rlvr", i, row["id"]), "training seed")
        eq(
            [
                len(g[k])
                for k in (
                    "scores",
                    "token_ids",
                    "stopped",
                    "rewards",
                    "advantages",
                    "sampled_logprob_sums",
                    "replayed_logprob_sums",
                )
            ],
            [8] * 7,
            "RL group",
        )
        close(g["baseline"], baseline, "reward baseline")
        rewards = []
        typed = repeat = 0
        for s in g["scores"]:
            v = s["verification"]
            r = s["training_reward"]
            text = s["candidate"]
            check_scope3(v)
            dst, unresolved = normalized_pair(native, row, text, v)
            typed += v["typed"]
            if v["typed"]:
                eq(v["source_ast_sha256"], ref["source_ast_sha256"], "source AST")
                eq(
                    r["normalized_source_sha256"],
                    ref["normalized_source_sha256"],
                    "normalized source",
                )
                eq(r["normalized_candidate_sha256"], dst, "normalized candidate")
            kind = "normalized_ast" if v["typed"] else "rendered_text"
            ident = (kind, dst if v["typed"] else digest(text))
            prior = seen[ident]
            seen[ident] += 1
            penalty = -min(2.0, scale * (2.0 - 1.0 / prior)) if prior and v["typed"] else 0.0
            repeat += int(prior > 0 and v["typed"])
            untyped = 0.0 if v["typed"] else -1.0
            eligible = v["accepted"] and outside(v)
            why = "outside_candis_check_failed"
            if eligible:
                if dst == ref["normalized_source_sha256"]:
                    why = "normalized_input"
                elif dst in ref["normalized_teacher_sha256"]:
                    why = "normalized_teacher"
                elif dst in novel:
                    why = "normalized_repeat"
                elif unresolved:
                    why = "unresolved_normalization"
                else:
                    why = "first_normalized_nonteacher"
                    novel.add(dst)
            bonus = 2.0 if why == "first_normalized_nonteacher" else 0.0
            reward = v["syntax_reward"] + v["accepted"] + bonus + penalty + untyped
            for field, val in dict(
                repeat_key_kind=kind,
                repeat_key_sha256=ident[1],
                prior_occurrences=prior,
                strict_accepted=v["accepted"],
                novelty_eligible=eligible,
                novelty_decision=why,
            ).items():
                eq(r[field], val, field)
            for field, val in dict(
                repeat_reward=penalty,
                untyped_reward=untyped,
                syntax_reward=v["syntax_reward"],
                correctness_reward=int(v["accepted"]),
                novelty_reward=bonus,
                repeat_scale=scale,
                reward=reward,
            ).items():
                close(r[field], val, field)
            eq(bool(r.get("unresolved_normalization")), unresolved, "unresolved repeat key")
            close(s["reward"], reward, "total score")
            counts.update(draws=1, verified=int(v["accepted"]), untyped=int(not v["typed"]))
            rewards.append(reward)
        ensure(math.isfinite(g["gradient_norm"]) and g["gradient_norm"] >= 0, "gradient")
        ensure(
            all(1 <= len(t) <= 96 for t in g["token_ids"])
            and all(
                math.isfinite(v)
                for v in [*g["sampled_logprob_sums"], *g["replayed_logprob_sums"], g["policy_loss"]]
            ),
            "nonfinite step",
        )
        next_scale = min(2.0, max(0.5, scale + 0.25 * (repeat / typed - 0.5))) if typed else scale
        ctl = g["controller"]
        eq((ctl["typed_draws"], ctl["typed_repeats"]), (typed, repeat), "controller totals")
        close(ctl["repeat_scale"], scale, "controller prior scale")
        close(ctl["next_repeat_scale"], next_scale, "next controller scale")
        for j, reward in enumerate(rewards):
            close(g["rewards"][j], reward, "training ledger reward")
            close(g["advantages"][j], sum(z - baseline for z in rewards[j:]), "return-to-go")
        # Single-sample microbatches record the unweighted completion log-probability.
        expected_loss = (
            sum(-lp * adv for lp, adv in zip(g["replayed_logprob_sums"], g["advantages"])) / 8
        )
        ensure(
            math.isclose(g["policy_loss"], expected_loss, rel_tol=4e-5, abs_tol=1e-4),
            "on-policy loss/replay",
        )
        counts.update(
            typed=typed,
            typed_repeats=repeat,
            discoveries=len(novel),
            updates=int(g["gradient_norm"] > 0),
        )
        scale = next_scale
        baseline = 0.9 * baseline + 0.1 * mean(rewards)
    for k in ("draws", "typed", "discoveries", "verified", "updates"):
        eq(counts[k], report[k], "training report " + k)
    eq(counts["updates"], n, "nonzero gradient updates")
    return dict(
        arm=arm,
        inputs=n,
        nonzero_updates=counts["updates"],
        **counts,
        base_revision=report["base_revision"],
        parent_adapter_sha256=lineage,
        adapter_sha256=report["adapter_sha256"],
        ledger_sha256=report["ledger_sha256"],
        terminal_repeat_scale=scale,
        **native.counters,
    )


def uniform8(row):
    from rl.equality_explorer.policy import Prompt, menu_options
    from rl.equality_explorer.proposals import proposal_candidates

    options, edits = menu_options(
        SimpleNamespace(config=SimpleNamespace(positions=512)),
        Prompt.read(row["context"], row["source"]),
        proposal_candidates(row["source"]),
    )
    eligible = [
        opt for opt, edit in zip(options, edits, strict=True) if len(edit.replacement) - 1 <= 32
    ]
    return (
        random.Random(seed("evaluation", row["id"], "uniform_menu")).choices(eligible, k=8)
        if eligible
        else [row["source"]] * 8
    )


def heldout(arm, work, repo, recipe, native):
    n = recipe["heldout_inputs"]
    sched = rows(work / "schedules/heldout.jsonl")[:n]
    keyset = {r["input_key"] for r in sched}
    eq(len(keyset), n, "unique held-out keys")
    ensure(
        not keyset & {r["input_key"] for r in rows(work / "schedules/train.jsonl")},
        "training/heldout overlap",
    )
    teachers = teacher_surfaces(work, sched, "test")
    if arm != "uniform":
        gen, groups = profile(work / "generated" / arm, "evaluate", repo, recipe)
        decoder = Decoder(gen, repo)
        eq((len(groups), gen["inputs"], gen["draws"]), (n, n, 8 * n), "generated cohort size")
        eq(
            gen.get("parent_adapter_sha256"),
            (
                None
                if arm == "untuned"
                else sha(work / "training" / arm / "adapter/adapter_model.safetensors")
            ),
            "generation lineage",
        )
        eq(gen["dataset_sha256"], sha(work / "cohort/dataset/examples.jsonl"), "generation dataset")
    folder = work / "scored" / arm
    report = read(folder / "summary.json")
    draws = rows(folder / "draws.jsonl")
    credited = rows(folder / "discoveries.jsonl")
    eq(len(draws), 8 * n, "held-out budget")
    eq(sha(folder / "draws.jsonl"), report["draws_sha256"], "scored ledger")
    eq(sha(folder / "discoveries.jsonl"), report["discoveries_sha256"], "discovery ledger")
    eq(report["acgn_commit"], FROZEN, "scoring ACGN")
    eq(report["verifier_build_sha256"], sha(repo / "build/verifier/build.json"), "build receipt")
    eq(report["normalizer_sha256"], sha(repo / "build/normalizer/build.json"), "normalizer receipt")
    eq(report["cohort_sha256"], digest("\n".join(r["input_key"] for r in sched)), "ordered cohort")
    pairs = set()
    undetermined = set()
    inputs_hit = set()
    uncertainty = Counter()
    counts = Counter()
    ordered_credits = []
    for i, r in enumerate(sched):
        k = r["input_key"]
        src = native.normalized(r["context"], r["source"])
        ensure(not src.get("unresolved_obligations"), "unresolved reference")
        ns = [native.normalized(r["context"], t) for t in sorted(teachers[k])]
        ensure(ns and all(not t.get("unresolved_obligations") for t in ns), "unresolved teachers")
        teacher_keys = {t["normalized_sha256"] for t in ns}
        g = draws[i * 8 : (i + 1) * 8]
        if arm != "uniform":
            generated = groups[i]
            eq(
                (generated["id"], generated["input_key"], generated["seed"]),
                (r["id"], k, seed("qlora-heldout", r["id"])),
                "held-out schedule",
            )
            expected = generated["candidates"]
            decoder.check(generated, expected)
        else:
            expected = uniform8(r)
        eq([d["candidate"] for d in g], expected, "sampled held-out group")
        seen = set()
        for j, d in enumerate(g, 1):
            eq((d["id"], d["input_key"], d["ordinal"]), (r["id"], k, j), "scored draw identity")
            v = d["verification"]
            text = d["candidate"]
            check_scope3(v)
            dst, unresolved = normalized_pair(native, r, text, v)
            eq(dst, d["normalized_candidate"], "held-out normalized candidate")
            eq(
                bool(d.get("unresolved_normalization")),
                unresolved,
                "held-out unresolved obligations",
            )
            repeated = bool(v["typed"] and dst in seen)
            eq(repeated, d["typed_repeat"], "typed repeat")
            if v["typed"]:
                eq(src["ast_sha256"], v["source_ast_sha256"], "held-out source AST")
                seen.add(dst)
            pair = (k, dst)
            nonteacher = (
                dst is not None and dst != src["normalized_sha256"] and dst not in teacher_keys
            )
            unknown = v.get("canonical_status") == "CANONICAL_ERROR" or (
                v["accepted"] and v.get("canonical_equal") is None and "command_rules" not in v
            )
            qualify = v["accepted"] and nonteacher and (outside(v) or unknown)
            discovered = False
            if qualify:
                wider = d["scopes4_5"]
                if unknown:
                    eq(wider, None, "undetermined CanDis is not credited")
                    undetermined.add(pair)
                else:
                    ensure(
                        len(wider) == 2 and [x["scope"] for x in wider] == [4, 5],
                        "missing larger-scope evidence",
                    )
                    ensure(
                        all(x["status"] not in ("TIMEOUT", "ERROR") for x in wider),
                        "larger-scope infrastructure failed",
                    )
                if wider and all(scoped(x, q) for x, q in zip(wider, (4, 5), strict=True)):
                    if unresolved:
                        undetermined.add(pair)
                    elif pair not in pairs:
                        pairs.add(pair)
                        inputs_hit.add(k)
                        discovered = True
                        ordered_credits.append(
                            dict(
                                input_key=k,
                                first_draw=j,
                                candidate=text,
                                normalized_candidate=dst,
                                normalized_source=src["normalized_sha256"],
                                excluded_teacher_keys=sorted(teacher_keys),
                            )
                        )
            else:
                eq(d["scopes4_5"], None, "unexpected transfer checks")
            eq(discovered, d["discovery"], "per-draw discovery")
            counts.update(
                draws=1,
                typed=int(v["typed"]),
                typed_repeats=int(repeated),
                accepted=int(v["accepted"]),
            )
            if unknown:
                uncertainty["canonical_error_draws"] += 1
            if unresolved:
                uncertainty["unresolved_normalization_draws"] += 1
    eq(
        [
            {
                k: e[k]
                for k in (
                    "input_key",
                    "first_draw",
                    "candidate",
                    "normalized_candidate",
                    "normalized_source",
                    "excluded_teacher_keys",
                )
            }
            for e in credited
        ],
        ordered_credits,
        "discovery ledger",
    )
    for k, target in dict(
        **counts, inputs=n, discovery_inputs=len(inputs_hit), discoveries=len(pairs)
    ).items():
        eq(report[k], target, "test report " + k)
    close(
        report["typed_repeat_rate"], counts["typed_repeats"] / counts["typed"], "typed repeat rate"
    )
    unresolved_pairs = sorted(undetermined - pairs)
    return dict(
        arm=arm,
        inputs=n,
        **counts,
        typed_repeat_rate=counts["typed_repeats"] / counts["typed"],
        discovery_inputs=len(inputs_hit),
        distinct_verified=len(pairs),
        candidates_for_uncertainty_audit=len(unresolved_pairs),
        unresolved_candidate_keys=unresolved_pairs,
        uncertainty=dict(uncertainty),
        pair_set_sha256=digest(json.dumps(sorted(pairs), separators=(",", ":"))),
        ledger_sha256=report["draws_sha256"],
        **native.counters,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=["sft", "training", "heldout", "compare"])
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--repo", required=True, type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    repo, work = args.repo.resolve(), args.work.resolve()
    sys.path.insert(0, str(repo))
    eq(
        subprocess.check_output(
            ["git", "-C", str(repo / ".deps/acgn-v3.6"), "rev-parse", "HEAD"], text=True
        ).strip(),
        FROZEN,
        "ACGN checkout",
    )
    recipe = inputs(work, repo)
    if args.kind == "sft":
        result = sft(work, repo, recipe)
    elif args.kind == "compare":
        # Recompute all four using finalized native audit receipts, preserving content-addressed provenance links.
        comparison = read(work / "comparison.json")
        eq(comparison["acgn_commit"], FROZEN, "comparison dependency")
        receipts = work / "evidence/independent"
        result = {"arms": {}, "training": {}}
        for arm in ARMS:
            a = read(receipts / f"heldout-{arm}.json")
            eq(a["programme_sha256"], sha(Path(__file__)), "heldout audit code")
            eq(a["ledger_sha256"], sha(work / "scored" / arm / "draws.jsonl"), "final ledger hash")
            expect = {
                k: a[k]
                for k in (
                    "draws",
                    "typed",
                    "typed_repeats",
                    "typed_repeat_rate",
                    "discovery_inputs",
                )
            }
            eq(
                comparison["arms"][arm],
                dict(**expect, discoveries=a["distinct_verified"]),
                "comparison arm " + arm,
            )
            result["arms"][arm] = dict(
                **expect,
                distinct_verified=a["distinct_verified"],
                candidates_for_uncertainty_audit=a["candidates_for_uncertainty_audit"],
            )
        for arm in ("direct", "sft_rlvr"):
            audit = read(receipts / f"training-{arm}.json")
            eq(audit["programme_sha256"], sha(Path(__file__)), "training audit code")
            eq(
                audit["ledger_sha256"],
                sha(work / "training" / arm / "training.jsonl"),
                "final training ledgers",
            )
            eq(
                audit["adapter_sha256"],
                sha(work / "training" / arm / "adapter/adapter_model.safetensors"),
                "final adapter",
            )
            result["training"][arm] = dict(
                updates=audit["updates"],
                draws=audit["draws"],
                typed=audit["typed"],
                novelty=audit["discoveries"],
            )
        sft_info = read(receipts / "sft.json")
        eq(sft_info["programme_sha256"], sha(Path(__file__)), "SFT audit code")
        eq(sft_info["ledger_sha256"], sha(work / "training/sft/training.jsonl"), "final SFT ledger")
        eq(
            sft_info["adapter_sha256"],
            read(receipts / "training-sft_rlvr.json")["parent_adapter_sha256"],
            "SFT-parent hash",
        )
        result["sft_parent"] = sft_info["adapter_sha256"]
        result["matched_training_inputs"] = recipe["rlvr_steps"]
        result["matched_heldout_inputs"] = recipe["heldout_inputs"]
    else:
        with Native(repo) as native:
            if args.kind == "training":
                ensure(args.arm in ("direct", "sft_rlvr"), "choose a training arm")
                result = training(args.arm, work, repo, recipe, native)
            else:
                ensure(args.arm in ARMS, "choose a held-out arm")
                result = heldout(args.arm, work, repo, recipe, native)
    result.update(acgn_commit=FROZEN, seed=7493, programme_sha256=sha(Path(__file__)))
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=args.output.parent, delete=False) as f:
            f.write(payload)
            temp = Path(f.name)
        temp.replace(args.output)
    print(payload, end="")


if __name__ == "__main__":
    main()
