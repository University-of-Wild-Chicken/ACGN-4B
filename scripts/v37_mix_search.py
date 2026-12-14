#!/usr/bin/env python3
"""Alternate the two sealed adapters on one stateful CanDis v3.7 residual search."""

import time

INVOKED = time.monotonic()

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import random
from types import SimpleNamespace
from unittest.mock import patch

from audit_pivot32 import ROOT, canonical, file_hash, read, require, rows, write
import v37_higher_order_recovery as recovery
import v37_next_search as search
from v37_next_search import (
    registration as solo_registration,
    registry as solo_registry,
    check_protocol as solo_protocol,
)
from v37_next_native import validate
import v37_timeout

ARM = "sft-mix"
SEEDS = (7497, 7498, 7499)
SFT, RL = MEMBERS = ("sft-only", "sft-rlvr")
NAMES = {SFT: "default", RL: "child"}
V37 = ROOT / "evidence/v3.7"
MIX = V37 / ARM
WORK = ROOT / "build/v3.7-next" / ARM
DRIVER = Path(__file__).resolve()
PINS = {
    SFT: "d86e8b5b3639793ad315d3ae9c57ed2fec9eaa972ca8580744125fb0673808fc",
    RL: "5678ae932d61ca2d51c32efb6b3e25f43f965c372cb1f51763b9cbabb3a2a3f1",
}


def digest(obj):
    return sha256(canonical(obj)).hexdigest()


def allocation():
    return read(search.BASELINE / "handoff.json")["allocation"]


def starters(seed, plan):
    """Keep the original eight-input CUDA batches intact and balance the odd tail."""
    require(
        seed in SEEDS
        and len(plan) == 409
        and len({r["input_key"] for r in plan}) == 409
        and Counter(r["draws"] for r in plan) == {12: 125, 13: 284},
        "Wrong seed or budget",
    )
    features = [(r["draws"] == 13, r["origin"] == "alloy4fun") for r in plan]
    batches = [
        tuple(map(sum, zip(*[(odd, h, odd and h) for odd, h in features[i : i + 8]])))
        for i in range(0, len(plan), 8)
    ]
    require(tuple(map(sum, zip(*batches))) == (284, 217, 153), "Unexpected allocation by origin")
    # Seed 7498 reverses every start in 7497. The third seed draws a new balanced split.
    rng = random.Random(f"sft-mix-v1/{7497 if seed==7498 else seed}")
    for _ in range(100000):
        chosen = set(rng.sample(range(51), 25) + [51])
        if tuple(map(sum, zip(*(batches[i] for i in chosen)))) == (142, 108, 76):
            return {
                r["input_key"]: SFT if ((i // 8 in chosen) != (seed == 7498)) else RL
                for i, r in enumerate(plan)
            }
    raise ValueError("No balanced split")


def member(first, ordinal):
    require(first in MEMBERS and 1 <= ordinal <= 13, "Wrong routing index")
    return first if ordinal % 2 else RL if first == SFT else SFT


def design(when):
    for name, h in PINS.items():
        validate(V37 / name, h)
    old = read(V37 / RL / "design.json")
    plan = {
        k: old[k]
        for k in (
            "allocation",
            "allocation_seed",
            "baseline_sha256",
            "draws_per_seed_arm",
            "evaluation_baseline",
            "human_residual_predicates",
            "larger_bounds",
            "mutation_slots_per_seed_arm",
            "pipeline",
            "release",
            "residual_predicates",
            "search",
            "search_policy",
            "audit",
            "timeout_recovery",
        )
    }
    inputs = allocation()
    plan.update(
        registered_utc=when,
        reference_artifact="bf0d3ad7b48f7c48a45581e0f3dfa9920cf3090d",
        source_sha256={
            p.name: file_hash(p)
            for p in [
                DRIVER,
                Path(recovery.__file__),
                ROOT / "scripts/v37_control_novelty.py",
                ROOT / "scripts/v37_control_forms.py",
                ROOT / "scripts/v37_child_compare.py",
                ROOT / "scripts/v37_next_compare.py",
            ]
        },
        seeds=list(SEEDS),
        pair_order=[[ARM] for _ in SEEDS],
        arms={ARM: dict(members=list(MEMBERS), training_baseline="v3.7")},
        parent_manifests=PINS,
        exclusions=old["evidence_sha256"],
        algorithm="Alternate active PEFT adapters on one frozen NF4 base per seed. Retain the same per-input frontier, mutation pool, normalized keys and every sampled token path across switches. No training.",
        routing="One adapter per original batch per neural ordinal. Six draws each plus 142 of the 284 thirteenth draws each. Balance the human odd tail to within one. Reverse the 7497 starting order for 7498 and take a fresh split for 7499.",
        first_by_input={str(s): starters(s, inputs) for s in SEEDS},
        draws_per_member=2596,
        unsupported="Apply the existing typed higher-order rejection only to the precise joint CanDis declaration-type error and translator skolemization failure. Charge the draw and forbid correctness, promotion and discovery.",
        comparison="Reuse both sealed single-policy arms. Paired mix minus each on 7497–7499 with 10000 parent-cluster bootstrap samples, seed 7493, keeping search seeds and variants together. Previously inspected search seeds.",
        primary=["strict_outside", "strict_outside_humans"],
        secondary=[
            "any verified human coverage",
            "direct strict discoveries",
            "complete canonical inventory sensitivity",
        ],
        novelty="Use the original strict first-promotion, pooled veto, Z3 and wrapper filters. Exclude all 162918 contextual keys from expanded support and materialized proposals. Count each normalized pair once per run.",
    )
    return plan


def registration(study):
    if study != MIX:
        return solo_registration(study)
    plan = solo_registration(study)
    require(plan == design(plan["registered_utc"]), "Mixture design or dependencies changed")
    return plan


def registry(study, design, publish=False):
    if study != MIX:
        return solo_registry(study, design, publish)
    members = {}
    for name in MEMBERS:
        entries, _ = solo_registry(V37 / name, solo_registration(V37 / name))
        members[name] = entries[name]
    report = read(V37 / RL / "training" / RL / "report.json")
    require(
        report["parent"]["adapter_sha256"] == members[SFT]["adapter_sha256"]
        and report["info"]["initial_adapter"]["sha256"] == report["parent"]["tensor_sha256"]
        and members[SFT]["adapter_updates"] == 2732
        and members[RL]["adapter_updates"] == 706
        and members[SFT]["adapter_config_sha256"] == members[RL]["adapter_config_sha256"],
        "Unmatched lineage",
    )

    def combined(k):
        return digest({a: m[k] for a, m in members.items()})

    entry = dict(
        adapter={a: m["adapter"] for a, m in members.items()},
        adapter_algorithm="alternating SFT and RLOO",
        training_baseline="v3.7",
        members=members,
        adapter_sha256=combined("adapter_sha256"),
        adapter_config_sha256=combined("adapter_config_sha256"),
        training_report_sha256=combined("training_report_sha256"),
        correctness_policy="verified-z3-tiered",
        adapter_updates=None,
        adapter_training_groups=None,
    )
    expected = dict(
        design_sha256=file_hash(MIX / "design.json"),
        driver_sha256=file_hash(DRIVER),
        policies={ARM: entry},
        digest_definition="SHA256 of the canonical JSON map from policy arm to the corresponding file digest.",
    )
    path = MIX / "policies.json"
    if publish:
        require(not path.exists(), "Registry already published")
        write(path, expected)
    require(read(path) == expected, "Mixture policy drift")
    return expected["policies"], file_hash(path)


def check_protocol(study, folder, seed, arm, entry, registry_sha):
    if study != MIX:
        return solo_protocol(study, folder, seed, arm, entry, registry_sha)
    p = read(folder / "protocol.json")
    meta = p["model_metadata"]
    expected = read(search.REFERENCE)
    expected.update(
        arm=ARM,
        seed=seed,
        registered_protocol_sha256=file_hash(MIX / "design.json"),
        multiseed_runner_sha256=file_hash(DRIVER),
        model_metadata=meta,
    )
    require(
        p == expected
        and arm == ARM
        and seed in SEEDS
        and meta["route_sha256"] == digest(starters(seed, allocation())),
        "Changed mixture protocol or assignment",
    )
    search.check_model(meta, entry, registry_sha)


def select(model, name):
    model.set_adapter(NAMES[name], inference_mode=True)
    require(
        model.active_adapters == [NAMES[name]]
        and not model.training
        and not any(p.requires_grad for p in model.parameters()),
        "Inactive or unfrozen adapter",
    )


class Alternating:
    """Only the adapter changes. The original FrontierPolicy owns every observation."""

    def __init__(self, policy, first, members):
        self.policy = policy
        self.first = first
        self.members = members

    def observe(self, draw):
        self.policy.observe(draw)

    def generate_many(self, requests):
        import torch

        actors = {member(self.first[row["input_key"]], ordinal) for row, _, _, ordinal, _ in requests}
        require(len(actors) == 1, "Split decoder batch")
        actor = actors.pop()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        select(self.policy.model, actor)
        end.record()
        result = self.policy.generate_many(requests)
        # generate_many synchronizes the CUDA stream at the end of this batch.
        switch = begin.elapsed_time(end) / 1000.0
        for g in result:
            g.update(
                policy_arm=actor,
                policy_sha256=self.members[actor]["adapter_sha256"],
                switch_batch_gpu_s=switch,
                batch_gpu_s=g["batch_gpu_s"] + switch,
                gpu_s=g["gpu_s"] + switch / len(result),
            )
        return result


def load(args, index, bank, entry, stamp, first):
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file
    from v37_hard_train import parameter_digest

    members = entry["members"]
    policy, meta = search.policy_for(args, index, bank, members[SFT], stamp, INVOKED)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    model = policy.model
    model.load_adapter(
        ROOT / members[RL]["adapter"], NAMES[RL], is_trainable=False, local_files_only=True
    )
    model.eval()
    hashes = {}
    for a in MEMBERS:
        select(model, a)
        state = get_peft_model_state_dict(model, adapter_name=NAMES[a])
        original = load_file(ROOT / members[a]["adapter"] / "adapter_model.safetensors", device="cpu")
        hashes[a] = parameter_digest(state)
        require(
            len(state) == 256 and hashes[a] == parameter_digest(original), "Loaded adapter tensor drift"
        )
    require(hashes[SFT] != hashes[RL], "Policies have identical weights")
    end.record()
    end.synchronize()
    meta.update(entry)
    meta.update(
        adapter_report_sha256=entry["training_report_sha256"],
        loaded_tensors=hashes,
        route_sha256=digest(first),
        startup_wall_s=time.monotonic() - INVOKED,
        startup_gpu_s=meta["startup_gpu_s"] + start.elapsed_time(end) / 1000.0,
    )
    search.check_model(meta, entry, stamp)
    return Alternating(policy, first, members), meta


def unsupported(row, v):
    identity = (row["id"], v.get("source_ast_sha256"), v.get("candidate_ast_sha256"))
    if v.get("status") != "SOLVER_ERROR" or any(
        not isinstance(k, str) or len(k) != 64 for k in identity[1:]
    ):
        return False
    with patch.object(recovery, "EXPECTED", identity):
        return recovery.matches(row, v)


def guarded(engine):
    local = v37_timeout.guard_frontier(engine).__init__.__globals__
    strict = local["checked_native"]

    def verify(verifier, row, text, semantic):
        v = strict(verifier, row, text, semantic)
        if unsupported(row, v):
            return dict(
                v,
                status="HIGHER_ORDER_UNSUPPORTED",
                fallback_original_status=v["status"],
                fallback_guard_sha256=file_hash(DRIVER),
            )
        return v

    local["checked_native"] = verify
    return engine


def verify_routes(folder, seed):
    plan = allocation()
    first = starters(seed, plan)
    actors = read(MIX / "policies.json")["policies"][ARM]["members"]
    budgets = {r["input_key"]: r["draws"] for r in plan}
    counts = Counter()
    per = defaultdict(dict)
    promoted = defaultdict(dict)
    origins = {r["input_key"]: r["origin"] for r in plan}
    human = Counter()
    batches = {}
    switches = Counter()
    fallbacks = []
    conditioned = Counter()
    for d in rows(folder / "draws.jsonl.gz"):
        k = d["input_key"]
        v = d.get("verification") or {}
        if v.get("fallback_guard_sha256"):
            require(
                v["fallback_guard_sha256"] == file_hash(DRIVER)
                and v["status"] == "HIGHER_ORDER_UNSUPPORTED"
                and v["fallback_original_status"] == "SOLVER_ERROR"
                and unsupported(d, dict(v, status="SOLVER_ERROR"))
                and not any(
                    d.get(x) for x in ("discovery", "possible_discovery", "promoted", "scopes4_5")
                ),
                "Invalid fallback",
            )
            fallbacks.append([k, d["ordinal"]])
        actor = "mutation"
        if d["stage"] == "model":
            g = d["generation"]
            ordinal = len(per[k]) + 1
            actor = member(first[k], ordinal)
            require(
                g["policy_arm"] == actor
                and g["policy_sha256"] == actors[actor]["adapter_sha256"]
                and g["model_ordinal"] == d["model_ordinal"] == ordinal
                and g["sampled_source_slots"] == list(per[k])
                and g["known_pivots"] == len(promoted[k])
                and 0 <= g["switch_batch_gpu_s"] <= g["batch_gpu_s"]
                and batches.setdefault(g["decoder_batch"], actor) == actor,
                "Policy routing or shared history drift",
            )
            parent = g["conditioning_parent_slot"]
            if parent:
                owner, norm = promoted[k][parent]
                require(g["conditioning_parent_key"] == norm, "Unshared pivot")
                conditioned[f"{owner} to {actor}"] += 1
            if ordinal > 1:
                require(list(per[k].values())[-1] != actor, "No alternation")
                switches[actor] += 1
            per[k][d["ordinal"]] = actor
            counts[actor] += 1
            if origins[k] == "alloy4fun":
                human[actor] += 1
        if d["discovery"]:
            promoted[k][d["ordinal"]] = (actor, d["normalized_candidate"])
    require(
        {k: len(v) for k, v in per.items()} == budgets
        and counts == {SFT: 2596, RL: 2596}
        and sorted(human.values()) == [1378, 1379]
        and sum(switches.values()) == 4783,
        "Unbalanced search",
    )
    return dict(
        inputs=len(per),
        neural=dict(counts),
        human_neural=dict(human),
        with_cross_masks=dict(switches),
        conditioned=dict(conditioned),
        unsupported=fallbacks,
        batches=len(batches),
        draws_sha256=file_hash(folder / "draws.jsonl.gz"),
    )


def run_one(stage, seed, base, screen, index, bank, entry, stamp, first):
    folder = WORK / f"seed-{seed}" / ARM
    raw = folder.with_suffix(".raw")
    design_sha = file_hash(MIX / "design.json")
    if stage == "run":
        require(not folder.exists() and not raw.exists(), "Prior search present")
        params = SimpleNamespace(
            condition="frontier",
            exclusion="all-sampled",
            adapter=ROOT / entry["members"][SFT]["adapter"],
            base=base,
            search_seed=seed,
            limit=None,
            output=raw,
            batch_size=8,
        )
        policy, meta = load(params, index, bank, entry, stamp, first)
        runtime = search.NativeSearch(
            search.RELEASE,
            search.CLASSES,
            search.NORMALIZER,
            guarded(search.frontier_type(seed)),
            design_sha,
            DRIVER,
        )
        search.run_residual(params, policy, screen, meta, INVOKED, runtime=runtime)
        search.name_arm(raw, folder, ARM)
    if stage == "replay":
        folder = MIX / f"seed-{seed}" / ARM
        validate(folder)
    check_protocol(MIX, folder, seed, ARM, entry, stamp)
    if stage != "run":
        tokenizer, stops = search.replay_tokenizer(base)
        result = search.replay_prompts(
            screen, folder, tokenizer, stops, index=index, registration=design_sha
        )
        result["routes"] = verify_routes(folder, seed)
        target = folder / "prompt-audit.json"
        if stage == "audit" and not target.exists():
            write(target, result)
        require(read(target) == result, "Prompt, mask or routing replay changed")
        if stage == "audit":
            search.seal_arm(folder, MIX / f"seed-{seed}" / ARM, screen)
        print(seed, result["routes"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["prepare", "check", "run", "audit", "replay"])
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--base", type=Path, default=WORK.parent / "base")
    args = cli.parse_args()
    if args.stage == "prepare":
        plan = design(datetime.now(timezone.utc).isoformat())
        MIX.mkdir()
        write(MIX / "design.json", plan)
    plan = registration(MIX)
    entries, stamp = registry(MIX, plan, publish=args.stage == "prepare")
    screen, index, bank = search.inputs(plan)
    require(
        allocation()
        == [
            dict(
                id=r["id"],
                input_key=r["input_key"],
                origin=r["origin"],
                draws=screen.budgets[r["input_key"]],
            )
            for r in screen.residual
        ],
        "Handoff ordering changed",
    )
    if args.stage in ("prepare", "check"):
        print(
            "Verified 409 inputs, 2,596 draws per policy and 15,576 mutation slots per seed", flush=True
        )
        return
    require(args.seed is not None, "Specify the search seed")
    run_one(
        args.stage,
        args.seed,
        args.base.resolve(),
        screen,
        index,
        bank,
        entries[ARM],
        stamp,
        plan["first_by_input"][str(args.seed)],
    )


if __name__ == "__main__":
    main()
