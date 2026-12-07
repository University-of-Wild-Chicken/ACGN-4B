"""Recount the three prespecified paired search runs and bootstrap their mean difference by parent."""

import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import random
from statistics import mean

from audit_pivot32 import INPUTS, ROOT, file_hash, read, require, rows
from frontier_discoveries import parent_clusters
from rl.equality_explorer.train import stable_seed


SEEDS = (7494, 7495, 7496)
ARMS = ("rloo-all", "escape-all")
STUDY = ROOT / "evidence/v3.6/full-menu-multiseed"
PREVIOUS = ROOT / "evidence/v3.6/full-menu-406"
BOOTSTRAPS = 10000


def observed(directory, seed, assignments, registered):
    """Rebuild credited keys and first-producing stages from the sealed slot events."""
    summary = read(directory / "summary.json")
    protocol = read(directory / "protocol.json")
    path = directory / "draws.jsonl.gz"
    require(summary["complete_dataset"] and summary["draws_sha256"] == file_hash(path), "Unsealed arm")
    require(
        registered["allocation_sha256"] == file_hash(directory / "allocation.json"), "Allocation changed"
    )
    require(
        protocol["model_metadata"]["adapter_sha256"] == registered["adapter_sha256"][directory.name],
        "Unexpected checkpoint",
    )
    probes = Counter()
    credited = {}
    for d in rows(path):
        key = d["input_key"]
        require(key in assignments, "Unexpected input")
        if d["stage"] == "model":
            probes[key] += 1
            expected = stable_seed(seed, "frontier-bm25-v1", key, probes[key])
        else:
            expected = stable_seed(seed, "frontier-distinct-v1", key, d["ordinal"])
        require(d["seed"] == expected, "A draw came from another RNG stream")
        if d["discovery"]:
            pair = key, d["normalized_candidate"]
            require(
                pair[1] and pair not in credited and d["stage"] in {"model", "root", "pivot"},
                "Duplicate or unrecognized discovery",
            )
            credited[pair] = (d["candidate"], d["stage"])
    require(probes == assignments and sum(probes.values()) == 5192, "Different probe allocation")
    return credited, summary["draws_sha256"]


def stress(path):
    """Preserve the exact surface that exhibited a witness before pooling by normalized key."""
    checked, failed, inconclusive = set(), set(), set()
    for d in rows(path):
        surface = d["input_key"], d["normalized_candidate"], d["candidate"]
        require(surface not in checked, "Duplicated stress record")
        checked.add(surface)
        if any(c.get("mismatch") is True for c in d["checks"]):
            failed.add(surface)
        if any("mismatch" not in c for c in d["checks"]):
            inconclusive.add(surface)
    return checked, failed, inconclusive


def counts(survivors, human):
    people = {pair for pair in survivors if pair[0] in human}
    neural = sum(stage == "model" for _, stage in survivors.values())
    return dict(
        rewrites=len(survivors),
        human_rewrites=len(people),
        all_hits=len({k for k, _ in survivors}),
        human_hits=len({k for k, _ in people}),
        model_first=neural,
        mutation_first=len(survivors) - neural,
    )


def paired_hits(left, right, human):
    a, b = (human & {k for k, _ in group} for group in (left, right))
    return dict(gained=len(b - a), lost=len(a - b), both=len(a & b), neither=len(human - a - b))


def paired_interval(clusters, totals):
    """Draw each parent once for all three seeds and both arms in each replicate."""
    deltas = [sum(totals[k] for k in group) for group in clusters]
    rng = random.Random(7493)
    draws = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(SEEDS) for _ in range(BOOTSTRAPS))
    return [draws[249], draws[9749]]


def sign_summary(left, right):
    deltas = [b - a for a, b in zip(left, right, strict=True)]
    wins, losses = sum(x > 0 for x in deltas), sum(x < 0 for x in deltas)
    n = wins + losses
    # Exact two-sided probability conditional on the non-tied seed signs.
    probability = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n) if n else 1.0
    return dict(
        mean_rloo=mean(left),
        mean_escape=mean(right),
        mean_difference=mean(deltas),
        min_difference=min(deltas),
        max_difference=max(deltas),
        wins=wins,
        losses=losses,
        ties=len(deltas) - n,
        sign_probability_two_sided=probability,
    )


def analyze(study):
    registered = read(study / "protocol.json")
    require(tuple(registered["independent_search_seeds"]) == SEEDS, "Different primary seeds")
    inputs = {d["input_key"]: d for d in rows(INPUTS / "schedules/heldout.jsonl")}
    allocation = PREVIOUS / "rloo-all/allocation.json"
    require(file_hash(allocation) == registered["allocation_sha256"], "Different residual")
    assigned = {d["input_key"]: d["draws"] for d in read(allocation)}
    require(Counter(assigned.values()) == {12: 86, 13: 320}, "Incorrect allocation")
    human = {k for k in assigned if inputs[k]["origin"] == "alloy4fun"}
    require(len(human) == 216, "Different human population")
    checked, witnesses, inconclusive = stress(study / "audit/stress.jsonl.gz")
    old_witnesses = stress(PREVIOUS / "audit/stress.jsonl.gz")[1]
    bad = {(k, n) for k, n, _ in witnesses}
    old_bad = {(k, n) for k, n, _ in old_witnesses}
    pending = {(k, n) for k, n, _ in inconclusive} - bad
    seen, stages, by_seed, digests = set(), {}, {}, {}
    for seed in SEEDS:
        folder = study / f"seed-{seed}"
        sampled = {}
        for arm in ARMS:
            sampled[arm], digests[f"{seed}/{arm}"] = observed(folder / arm, seed, assigned, registered)
        surfaces = {(*pair, text) for data in sampled.values() for pair, (text, _) in data.items()}
        seen.update(surfaces)
        local_bad = {(k, n) for k, n, _ in surfaces & witnesses}
        result = {}
        stages[seed] = {}
        for arm, original in sampled.items():
            clean = {p: v for p, v in original.items() if p not in bad}
            stages[seed][arm] = clean
            result[arm] = dict(
                **counts(clean, human),
                raw_pairs=len(original),
                inconclusive_pairs=len(clean.keys() & pending),
                within_seed_only=counts({p: v for p, v in original.items() if p not in local_bad}, human),
                also_remove_historical=counts(
                    {p: v for p, v in clean.items() if p not in old_bad}, human
                ),
            )
        result["difference"] = {
            m: result["escape-all"][m] - result["rloo-all"][m]
            for m in (
                "rewrites",
                "human_hits",
                "all_hits",
                "human_rewrites",
                "model_first",
                "mutation_first",
            )
        }
        result["human_paired"] = paired_hits(stages[seed][ARMS[0]], stages[seed][ARMS[1]], human)
        by_seed[seed] = result
    require(checked == seen, "Missing or unexpected credited spelling in adjudication")

    parents = parent_clusters(inputs)
    primary = {}
    for name, keys in (("rewrites", assigned.keys()), ("human_hits", human)):
        groups = [members for g in parents if (members := [k for k in g if k in keys])]
        n_draws = Counter()
        for seed in SEEDS:
            for arm, sign in zip(ARMS, (-1, 1), strict=True):
                per_input = Counter(k for k, _ in stages[seed][arm] if k in keys)
                for k, n in per_input.items():
                    n_draws[k] += sign * (n if name == "rewrites" else 1)
        l, r = ([by_seed[s][arm][name] for s in SEEDS] for arm in ARMS)
        require(
            sum(n_draws.values()) == sum(r) - sum(l), "Cluster aggregation disagrees with seed counts"
        )
        primary[name] = dict(
            **sign_summary(l, r), interval95=paired_interval(groups, n_draws), parent_clusters=len(groups)
        )

    reaches = {arm: {s: {k for k, _ in stages[s][arm]} & human for s in SEEDS} for arm in ARMS}
    subjects = []
    for k in sorted(human):
        reached = {arm: [s for s in SEEDS if k in reaches[arm][s]] for arm in ARMS}
        if any(reached.values()):
            subjects.append(dict(input_key=k, id=inputs[k]["id"], **reached))
    old = read(PREVIOUS / "paired-intervals.json")["populations"]
    previous = {
        arm: dict(
            rewrites=old["all"]["arms"][arm]["rewrites"],
            human_hits=old["human"]["arms"][arm]["inputs_hit"],
        )
        for arm in ARMS
    }
    return dict(
        seeds=by_seed,
        fresh_only=primary,
        previously_observed=dict(search_seed=7493, **previous),
        human_subjects_reached=subjects,
        human_subjects_never_reached=len(human) - len(subjects),
        bootstrap=dict(
            resamples=BOOTSTRAPS,
            seed=7493,
            unit="eligible parent",
            conditional_on="three fresh seeds, two fixed checkpoints",
        ),
        hashes=dict(
            draws=digests,
            stress=file_hash(study / "audit/stress.jsonl.gz"),
            historical_stress=file_hash(PREVIOUS / "audit/stress.jsonl.gz"),
            plan=file_hash(study / "statistical-plan.md"),
            protocol=file_hash(study / "protocol.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    print(json.dumps(analyze(parser.parse_args().study), sort_keys=True, indent=2))
