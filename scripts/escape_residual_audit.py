#!/usr/bin/env python3
"""Independently check a CPU screen, residual trajectories, and their bounded discoveries."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

from audit_pivot32 import (
    COMMIT,
    INPUTS,
    ROOT,
    decision,
    file_hash,
    indexed,
    payload_hash,
    read,
    require,
    rows,
)
from escape_baseline import FRONTIER, RepeatHistory, load_draws
from frontier_discoveries import checks, interval, paired, parent_clusters
from pivot_attrition import sealed_support

OLD = ROOT / "evidence/v3.6/pivot-search-32"
RESIDUAL = ROOT / "evidence/v3.6/escape-residual"
ARMS = ("residual-rloo-discoveries", "residual-rloo-all", "residual-escape-all")
CUTS = (1, 4, 8, 11, 12)
SLOT_CAPS = (1, 4, 8, 16, 32, 44, 48)


def expected_seed(*parts):
    data = ":".join(map(str, (7493, *parts))).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "little") % (2**63)


@dataclass
class Outcome:
    pairs: set = field(default_factory=set)
    outside: set = field(default_factory=set)
    neural: set = field(default_factory=set)

    def observe(self, draw, support):
        if draw["discovery"]:
            key = draw["input_key"]
            norm = draw["normalized_candidate"]
            pair = key, norm
            require(
                norm is not None and pair not in self.pairs, "Duplicate confirmed pair in a search"
            )
            self.pairs.add(pair)
            if norm not in support[key]:
                self.outside.add(pair)
            if draw["stage"] == "model":
                self.neural.add(pair)

    def counts(self, inputs):
        def group(keys):
            selected = {p for p in self.pairs if p[0] in keys}
            outside = selected & self.outside
            return dict(
                inputs=len(keys),
                discoveries=len(selected),
                hit_inputs=len({p[0] for p in selected}),
                outside_full_menu=len(outside),
                off_menu_inputs=len({p[0] for p in outside}),
                neural_discoveries=len(selected & self.neural),
                off_menu_neural=len(outside & self.neural),
            )

        return {
            origin: group(
                {k for k, r in inputs.items() if origin == "all" or origin == r["origin"]}
            )
            for origin in ("all", "alloy4fun", "synthetic")
        }

    def union(self, other):
        return Outcome(
            self.pairs | other.pairs, self.outside | other.outside, self.neural | other.neural
        )


def register(draw, surfaces):
    if draw["discovery"] or draw["possible_discovery"]:
        s = draw["input_key"], draw["candidate"]
        expected = (draw["normalized_candidate"], "verified" if draw["discovery"] else "unresolved")
        require(
            surfaces.setdefault(s, expected) == expected,
            "The same surface changed verification status",
        )


def concentration(outcome, clusters):
    by_input = Counter(k for k, _ in outcome.pairs)
    by_parent = [sum(by_input[k] for k in members) for members in clusters]
    return {
        "eligible_parents": len(by_parent),
        "parents_reached": sum(n > 0 for n in by_parent),
        "largest_single_input_yield": max(by_input.values(), default=0),
        "largest_single_parent_yield": max(by_parent, default=0),
        "inputs_by_positive_yield": dict(sorted(Counter(by_input.values()).items())),
        "parents_by_yield": dict(sorted(Counter(by_parent).items())),
    }


def cpu_screen(folder, inputs, support, surfaces):
    summary, events = load_draws(folder)
    require(
        summary["inputs"] == len(inputs) == 649 and summary["budget"] == 32, "Incomplete CPU screen"
    )
    old, previous = load_draws(FRONTIER / "exclusive/symbolic-multi")
    seq = defaultdict(list)
    initial = Outcome()
    fields = (
        "id",
        "input_key",
        "ordinal",
        "stage",
        "candidate",
        "normalized_candidate",
        "typed",
        "first_output",
        "reason",
        "discovery",
        "possible_discovery",
        "parent_slot",
        "eligible_before_draw",
        "sat_calls",
        "rewarder_sat_calls",
    )
    for d, published in zip(events, previous, strict=True):
        key = d["input_key"]
        require(
            all(d[k] == published[k] for k in fields) and key in inputs,
            "CPU prepass differs from sealed baseline",
        )
        require(d["ordinal"] == len(seq[key]) + 1, "Unexpected CPU search order")
        seq[key].append(d)
        initial.observe(d, support)
        register(d, surfaces)
    require(
        set(seq) == set(inputs) and {len(v) for v in seq.values()} == {32}, "Incomplete CPU history"
    )
    hit = {key for key, _ in initial.pairs}
    residual = {key: r for key, r in inputs.items() if key not in hit}
    require(
        len(initial.pairs) == 1065 and len(hit) == 208 and len(residual) == 441,
        "Unexpected screen result",
    )
    # No residual parent was promoted. Thus the capped root pool cannot supply a further unseen key.
    for key in residual:
        last = seq[key][-1]
        require(
            last["eligible_before_draw"] in (0, 1) and last["stage"] in ("exhausted", "root"),
            "A zero-hit input still has a candidate in its registered root pool",
        )
    return summary, seq, initial, residual


def historic(name, inputs, support):
    summary, events = load_draws(FRONTIER / name)
    outcome = Outcome()
    for draw in events:
        outcome.observe(draw, support)
    require(
        len(outcome.pairs) == summary["hit_at"]["32"]["discoveries"],
        "Changed historical comparison",
    )
    return outcome, summary


def replay_proofs(proof, surfaces, inputs, native):
    path = OLD / "audit/references.json"
    require(
        file_hash(path) == read(OLD / "audit/receipt.json")["audit_files"]["references.json"],
        "Changed teacher or source exclusions",
    )
    refs = read(path)
    if native:
        tmp = proof.with_suffix(".partial")
        checks(surfaces, inputs, refs, tmp)
        tmp.replace(proof)
    seen, border = set(), []
    for case in rows(proof):
        key = case["input_key"]
        skey = key, case["candidate"]
        require(skey in surfaces and skey not in seen, "Duplicate or unregistered native proof")
        expected_key, verdict = surfaces[skey]
        require(case["normalized_candidate"] == expected_key, "Independent normalization disagrees")
        status = decision(case, refs[key])
        if verdict == "verified":
            require(status == "verified", "Fresh native evidence disagrees with credited search")
        else:
            border.append(
                dict(input_key=key, normalized_candidate=expected_key, replay_outcome=status)
            )
        seen.add(skey)
    require(seen == set(surfaces), "Incomplete coverage of credited and borderline surfaces")
    return dict(
        proof_sha256=file_hash(proof), verified_surfaces=len(seen) - len(border), borderline=border
    )


def residual_arm(folder, inputs, residual, cpu, cpu_history, support, surfaces, require_no_repeat):
    summary, events = load_draws(folder)
    protocol = read(folder / "protocol.json")
    meta = protocol["model_metadata"]
    name = summary["arm"]
    published_dir = FRONTIER / "bm25-frontier-rloo"
    load_draws(published_dir)
    published = read(published_dir / "protocol.json")
    shared_policy = (
        "condition",
        "base_revision",
        "base_receipt_sha256",
        "bank_sha256",
        "model_loader_sha256",
        "temperature",
        "horizon",
        "context",
        "pivot_reserve",
        "retrieval",
        "retrieval_sha256",
        "prompt_builder_sha256",
        "decoder_sha256",
        "adapter_algorithm",
    )
    shared_protocol = (
        "batch_size",
        "seed",
        "acgn",
        "menu_sha256",
        "schedule_sha256",
        "references_sha256",
        "verifier_sha256",
        "normalizer_sha256",
    )
    require(
        all(meta[k] == published["model_metadata"][k] for k in shared_policy)
        and all(protocol[k] == published[k] for k in shared_protocol),
        "Mismatched generation, retrieval, batching or verifier settings",
    )
    require(
        summary["complete_dataset"]
        and protocol["acgn"] == COMMIT
        and protocol["cpu_draws_sha256"] == cpu["draws_sha256"]
        and protocol["cpu_protocol_sha256"] == cpu["protocol_sha256"],
        "Different CPU handoff",
    )
    checkpoint = "escape-rloo" if name == ARMS[2] else "rloo"
    checkpoint_dir = ROOT / "replication/adapters" / checkpoint
    arm_hash = file_hash(checkpoint_dir / "adapter/adapter_model.safetensors")
    require(
        meta["adapter_sha256"] == arm_hash
        and meta["adapter_training_groups"] == 706
        and meta["exclusion"] == ("all-sampled" if require_no_repeat else "discoveries")
        and (meta["correctness_policy"] == "candis-escape") == (name == ARMS[2]),
        "Different matched policy",
    )
    order = sorted(residual, key=lambda k: (expected_seed("residual-extra-v1", k), k))
    assigned = {k: 12 if i < 341 else 11 for i, k in enumerate(order)}
    allocation = folder / "allocation.json"
    exported = read(allocation)
    require(
        file_hash(allocation) == protocol["allocation_sha256"]
        and len(exported) == len(residual)
        and {d["input_key"]: d["draws"] for d in exported} == assigned,
        "Allocation disagrees with the precommitted per-input hash",
    )
    # The independent history includes even failed CPU attempts on each residual input.
    histories, prior = {}, {}
    for key in residual:
        state = RepeatHistory()
        for d in cpu_history[key]:
            state.observe(d)
        histories[key] = state
        prior[key] = {}
    outcome = Outcome()
    prefixes = {c: Outcome() for c in CUTS}
    slot_prefixes = {c: Outcome() for c in SLOT_CAPS}
    slot_tallies = {c: Counter() for c in SLOT_CAPS}
    prefix_tallies = {c: Counter() for c in CUTS}
    probes, ordinals, spends = Counter(), Counter(), Counter()
    strata = defaultdict(Counter)
    seeds, first_draws, bodies = {}, {}, {}
    batch_lengths = {}
    for d in events:
        key, slot = d["input_key"], d["ordinal"]
        require(
            key in residual and (d["id"], slot) == (inputs[key]["id"], 33 + ordinals[key]),
            "Search spent a probe on an easy input or changed CPU history",
        )
        ordinals[key] += 1
        require(ordinals[key] == d["residual_slot"], "Residual slot offset differs")
        require(
            d["parent_slot"] == 0
            or d["parent_slot"] is None
            or prior[key].get(d["parent_slot"]) == d["parent_key"],
            "Missing verified original-relative parent",
        )
        outcome.observe(d, support)
        register(d, surfaces)
        if d["discovery"]:
            prior[key][slot] = d["normalized_candidate"]
        rep = histories[key].observe(d)
        if d["stage"] == "model":
            probes[key] += 1
            i = probes[key]
            gen = d["generation"]
            length = len(gen["token_ids"])
            rep["generated_tokens"] = length
            rep["body_tokens"] = length - int(gen["stopped"])
            batch = gen["decoder_batch"]
            batch_lengths[batch] = max(batch_lengths.get(batch, 0), length)
            require(d["model_ordinal"] == i == gen["model_ordinal"], "Neural ordinal changed")
            require(
                gen["seed"] == expected_seed("frontier-bm25-v1", key, i), "Mismatched sample seed"
            )
            seeds[key, i] = gen["seed"]
            bodies[key, i] = tuple(gen["token_ids"]), gen["stopped"]
            if i == 1:
                first_draws[key] = (gen["prompt_sha256"], bodies[key, i], gen["padded_width"])
        for c in CUTS:
            if probes[key] <= c:
                prefixes[c].observe(d, support)
                prefix_tallies[c].update(rep)
                prefix_tallies[c].update(slots=1, evaluated=d["stage"] != "exhausted")
        for cap in SLOT_CAPS:
            if ordinals[key] <= cap:
                slot_prefixes[cap].observe(d, support)
                slot_tallies[cap].update(
                    slots=1, neural_draws=d["stage"] == "model", evaluated=d["stage"] != "exhausted"
                )
        for origin in ("all", inputs[key]["origin"]):
            strata[origin].update(rep)
        spends.update(
            slots=1,
            executed=d["stage"] != "exhausted",
            sat_calls=d["sat_calls"],
            rewarder_sat_calls=d["rewarder_sat_calls"],
            gpu_stream_seconds=d["gpu_s"],
            wall_seconds=d["wall_s"],
        )
    schedule = dict(probes)
    require(
        schedule == assigned and Counter(schedule.values()) == {11: 100, 12: 341},
        "Inconsistent 5,192-draw residual allocation",
    )
    require(
        all(ordinals[k] == 4 * n for k, n in probes.items()) and sum(probes.values()) == 5192,
        "Incomplete model/mutation budget",
    )
    require(
        not require_no_repeat or strata["all"]["exact_neural_body_repeats"] == 0,
        "Exact prior model token sequence escaped the block list",
    )
    full = summary["end_to_end"]
    require(
        spends["sat_calls"] == summary["sat_calls"] == full["sat_calls"] - cpu["sat_calls"]
        and spends["rewarder_sat_calls"] == summary["rewarder_sat_calls"]
        and spends["executed"] == summary["executed"]
        and full["allocated_slots"] == 41536
        and len(outcome.pairs) == summary["discoveries"] == full["discoveries"] - 1065
        and len({k for k, _ in outcome.pairs}) == summary["inputs_hit"] == full["inputs_hit"] - 208,
        "Ledger accounting differs from the measured endpoint",
    )
    require(
        math.isclose(spends["gpu_stream_seconds"], summary["gpu_s"])
        and math.isclose(spends["wall_seconds"], summary["actual_elapsed_wall_s"])
        and math.isclose(summary["inclusive_gpu_s"], summary["startup_gpu_s"] + summary["gpu_s"])
        and math.isclose(
            full["wall_s"], cpu["inclusive_elapsed_wall_s"] + summary["inclusive_elapsed_wall_s"]
        )
        and math.isclose(full["gpu_s"], summary["inclusive_gpu_s"])
        and math.isclose(
            summary["reserved_gpu_s"],
            summary["inclusive_elapsed_wall_s"] - meta["gpu_allocation_start_offset_s"],
        ),
        "Clock reconciliation failed",
    )
    spends.update(
        inclusive_wall_seconds=summary["inclusive_elapsed_wall_s"],
        inclusive_gpu_seconds=full["gpu_s"],
        reserved_gpu_seconds=summary["reserved_gpu_s"],
        decoder_batches=len(batch_lengths),
        batched_generation_steps=sum(batch_lengths.values()),
    )
    return dict(
        summary=summary,
        runtime={
            k: meta[k] for k in ("gpu", "packages", "cuda_runtime", "policy_sha256", "eos_ids")
        },
        residual=outcome,
        schedules=schedule,
        seeds=seeds,
        first=first_draws,
        bodies=bodies,
        counts=outcome.counts(residual),
        repeats=dict(strata),
        spends=spends,
        prefixes={
            k: dict(outcome=v.counts(residual), **prefix_tallies[k]) for k, v in prefixes.items()
        },
        slot_prefixes={
            k: dict(outcome=v.counts(residual), **slot_tallies[k]) for k, v in slot_prefixes.items()
        },
    )


def analyze(screen, folders, proof, native, full_root):
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    support = sealed_support(OLD)
    surfaces = {}
    cpu, history, init, residual = cpu_screen(screen, inputs, support, surfaces)
    full_summary = read(full_root / "summary.json")
    require(
        full_summary["cpu_draws_sha256"] == cpu["draws_sha256"], "Different full-menu screen source"
    )
    seals = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in (full_root / "SHA256SUMS").read_text().splitlines()
        )
    }
    for name in ("verified.jsonl.gz", "summary.json"):
        require(file_hash(full_root / name) == seals[name], "Full-menu evidence changed")
    full_hits = Outcome()
    for d in rows(full_root / "verified.jsonl.gz"):
        key, normalized = d["input_key"], d["normalized_candidate"]
        require(
            key in residual
            and normalized in support[key]
            and (key, normalized) not in full_hits.pairs,
            "Inconsistent full-menu discovery",
        )
        full_hits.pairs.add((key, normalized))
    solved = {k for k, _ in full_hits.pairs}
    still_empty = {k: r for k, r in residual.items() if k not in solved}
    require(
        len(solved)
        == len(full_hits.pairs)
        == full_summary["positives"]["all"]["all"]["rewrites"]
        == 35
        and len(still_empty) == 406,
        "Different unrestricted selection",
    )
    clusters = parent_clusters(inputs)
    residual_clusters = [
        list(set(members) & residual.keys())
        for members in clusters
        if any(key in residual for key in members)
    ]
    by_origin = {k: r["origin"] for k, r in inputs.items()}
    outcomes, measured, trials = {}, {}, {}
    for folder in folders:
        exported = read(folder / "summary.json")
        name = exported["arm"]
        require(name in ARMS and name not in trials, "Unknown or duplicate residual policy")
        result = residual_arm(
            folder, inputs, residual, cpu, history, support, surfaces, name != ARMS[0]
        )
        whole = init.union(result["residual"])
        trials[name] = result
        outcomes[name] = whole
        measured[name] = dict(
            draws_sha256=exported["draws_sha256"],
            protocol_sha256=exported["protocol_sha256"],
            residual=result["counts"],
            residual_concentration=concentration(result["residual"], residual_clusters),
            combined=whole.counts(inputs),
            combined_concentration=concentration(whole, clusters),
            repeats=result["repeats"],
            costs=result["spends"],
            combined_costs=exported["end_to_end"],
            prefixes=result["prefixes"],
            slot_prefixes=result["slot_prefixes"],
            full_root_sensitivity=dict(
                on_still_empty=result["residual"].counts(still_empty),
                neural_draws_on_still_empty=sum(result["schedules"][k] for k in still_empty),
                shared_pairs=len(full_hits.pairs & result["residual"].pairs),
                shared_inputs=len(solved & {k for k, _ in result["residual"].pairs}),
                union_on_primary_residual=full_hits.union(result["residual"]).counts(residual),
            ),
        )
    require(set(trials) == set(ARMS), "All residual policies are required")
    control = trials[ARMS[0]]
    for trial in trials.values():
        require(
            control["schedules"] == trial["schedules"] and control["seeds"] == trial["seeds"],
            "The neural slots, per-input draws or random streams differ between arms",
        )
        require(
            control["runtime"] == trial["runtime"],
            "Hardware, libraries or decoder differ between arms",
        )
        for key, (prompt, _, width) in control["first"].items():
            trial_prompt, _, trial_width = trial["first"][key]
            require(
                (prompt, width) == (trial_prompt, trial_width), "First prompt or padding differs"
            )
    blocked = trials[ARMS[1]]
    require(
        control["first"] == blocked["first"],
        "Matched mask arms differ before any prior neural sample",
    )
    changed_tokens = sum(v != blocked["bodies"][k] for k, v in control["bodies"].items())
    archive = {}
    for name in ("bm25-frontier", "bm25-frontier-rloo"):
        old, summary = historic(name, inputs, support)
        union = init.union(old)
        label = "cpu-plus-" + name
        outcomes[label] = union
        archive[label] = dict(
            draws_sha256=summary["draws_sha256"],
            combined=union.counts(inputs),
            on_residual=old.counts(residual),
            on_full_root_residual=old.counts(still_empty),
            additional_neural_draws=5192,
            additional_mutation_slots=15576,
        )
    comparisons = {}
    for left, right in (
        (ARMS[0], ARMS[1]),
        (ARMS[1], ARMS[2]),
        ("cpu-plus-bm25-frontier-rloo", ARMS[0]),
        ("cpu-plus-bm25-frontier-rloo", ARMS[2]),
    ):
        ls, rs = outcomes[left].pairs, outcomes[right].pairs
        comparisons[f"{right} minus {left}"] = dict(
            paired_counts=paired(ls, rs, by_origin),
            parent_paired_interval=interval(ls, rs, clusters),
        )
    return dict(
        commit=COMMIT,
        schedule_sha256=payload_hash(INPUTS / "schedules/heldout.jsonl"),
        cpu=dict(
            draws_sha256=cpu["draws_sha256"],
            totals=init.counts(inputs),
            exhausted_capped_root_inputs=len(residual),
            sat_calls=cpu["sat_calls"],
            wall_seconds=cpu["inclusive_elapsed_wall_s"],
        ),
        historical_unions=archive,
        full_root_sensitivity=dict(
            verified_sha256=seals["verified.jsonl.gz"],
            summary_sha256=seals["summary.json"],
            costs=full_summary["cost"],
            totals=full_hits.counts(residual),
            definition="The unrestricted one-step scan is a separate CPU control. All three registered "
            "continuations used the original 441-input allocation. Outcomes on the 406 "
            "full-menu zero-hit inputs use only their actual draws.",
        ),
        arms=measured,
        comparisons=comparisons,
        original_rloo_changed_token_sequences=changed_tokens,
        proof=replay_proofs(proof, surfaces, inputs, native),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=RESIDUAL)
    p.add_argument(
        "--full-root",
        type=Path,
        default=ROOT / "evidence/v3.6/escape-full-root",
        help="Unrestricted one-step control produced against the same CPU screen",
    )
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--native",
        action="store_true",
        help="Recheck every credited or borderline surface in fresh JVMs",
    )
    args = p.parse_args()
    result = analyze(
        args.root / "cpu-screen",
        [args.root / a for a in ARMS],
        args.proof,
        args.native,
        args.full_root,
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
