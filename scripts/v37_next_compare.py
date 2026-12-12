"""Independent cross-arm replay and paired human-parent inference for v3.7 search."""

import argparse
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_pivot32 import file_hash, read, require, rows, write
from frontier_discoveries import parent_clusters
from fullmenu406_verify import check_proof
from v37_audit_native import (
    ROOT,
    STUDY,
    check_native,
    publish_rows,
    schedule,
    term_worker,
)
from v37_costs import measured_run
from v37_next_native import OUT as ORIGINAL
from v37_next_native import PASS, PINS, pool, seal, validate
from v37_recovery_audit import POLICY
from v37_search_audit import handoff, verify_arm
from v37_trained_audit import check_policy as archived

TRAINED = STUDY.parent / "trained-multiseed"
UNTUNED = STUDY.parent / "untuned-residual"
HARD = STUDY.parent / "hard-residual"
DIAGNOSTIC = STUDY.parent / "diagnostic-feedback"
EARLY = (7494, 7495, 7496)
FRESH = (7497, 7498, 7499)
HUMAN = ("human_hits", "human_direct")
OUTCOMES = (*HUMAN, "clean", "pairs", "direct", "wall_s", "sat_calls", "cuda_stream_s")
COSTS = ("wall_s", "sat_calls", "gpu_s")


def plan(study):
    if study == UNTUNED:
        blocks = dict(archive=EARLY)
        arms = ["untuned", "rloo-all", "escape-all"]
        contrasts = [(a, "untuned") for a in arms[1:]]
    elif study == DIAGNOSTIC:
        blocks = dict(fresh=FRESH)
        arms = ["control", "diagnostic"]
        contrasts = [("diagnostic", "control")]
    elif study == HARD:
        blocks = dict(archive=EARLY, fresh=FRESH, combined=EARLY + FRESH)
        arms = ["untuned", "rloo-all", "hard-a", "hard-b"]
        contrasts = [(a, b) for a in arms[2:] for b in arms[:2]] + [
            ("hard-b", "hard-a")
        ]
    else:
        raise ValueError("Unknown experiment")
    runs = {}
    for seed in max(blocks.values(), key=len):
        for a in arms:
            root = study
            if seed in EARLY:
                if a == "untuned":
                    root = UNTUNED
                if a in {"rloo-all", "escape-all"}:
                    root = TRAINED
            runs[f"{seed}/{a}"] = (root, seed, a)
    return runs, arms, blocks, contrasts


def guard_incident(d):
    v = d.get("verification") or {}
    if not v.get("recovery"):
        require(
            v.get("status") not in {"TIMEOUT", "WORKER_ERROR"}, "Unresolved timeout"
        )
        return False
    require(
        v["recovery"] == "strict-double-timeout-concrete-mismatch"
        and v["recovery_policy_sha256"] == POLICY
        and v["typed"]
        and not v["accepted"]
        and v["counterexample"]
        and v["counterexample_instance"]
        and v["solver"] == "sat4j"
        and v["status"] == "COUNTEREXAMPLE"
        and v["canonical_status"] == "TIMEOUT"
        and v["canonical_equal"] is None
        and v["scope"] == v["bitwidth"] == v["maxseq"] == 3
        and v["correctness_reward"] == 0
        and len(v["strict_timeout_attempts"]) == 2
        and all(
            t["typed"] and t["status"] == "TIMEOUT" and t["seconds"] >= 59.5
            for t in v["strict_timeout_attempts"]
        )
        and not any(d[f] for f in ("promoted", "possible_discovery", "discovery")),
        "Unsafe timeout",
    )
    return True


def check_incidents(out, inputs, incidents, native):
    path = out / "incidents.json"
    if native:
        with tempfile.TemporaryDirectory() as tmp, term_worker(Path(tmp)) as request:
            for i in incidents:
                r = inputs[i["input_key"]]
                i["replay"] = request(
                    id=i["label"],
                    context=r["context"],
                    source=r["source"],
                    candidate=i["candidate"],
                    scope=3,
                    bitwidth=3,
                )
        write(path, incidents)
    data = read(path)
    require(len(data) == len(incidents), "Omitted timeout")
    for seen, entry in zip(incidents, data, strict=True):
        v = entry["replay"]
        require(
            entry == dict(seen, replay=v)
            and v["solver"] == "sat4j"
            and v["scope"] == v["bitwidth"] == 3
            and v["mismatch"]
            and v["assignments"]
            and v["source"] != v["candidate"],
            "No timeout witness",
        )


def verify_subset(
    root,
    name,
    seed,
    inputs,
    refs,
    warm,
    visited,
    receipts,
    claims,
    surfaces,
    *,
    check_policy,
    shared,
):
    from multiseed_ledger import (
        SEALED_FILES,
        manifest,
        add_claim,
        check_neural,
        check_symbolic,
    )
    from v37_search_audit import neural_slots
    from v37_audit_native import COMMIT, PIPELINE

    folder = root / f"seed-{seed}" / name
    files = manifest(folder, SEALED_FILES)
    p = read(folder / "protocol.json")
    check_policy(root, name, seed, p, receipts)
    expected = [
        r
        for r in read(shared / "handoff.json")["allocation"]
        if r["input_key"] in inputs
    ]
    allocation = {r["input_key"]: r["draws"] for r in expected}
    budget = sum(allocation.values())
    order = read(folder / "allocation.json")
    require(
        [r["input_key"] for r in order] == list(inputs)
        and all(
            r["draws"] == allocation[r["input_key"]]
            and r["id"] == inputs[r["input_key"]]["id"]
            for r in order
        )
        and len(order) == len(inputs) == len(allocation) == 146,
        "Wrong subset",
    )
    s = read(folder / "summary.json")
    audit = read(folder / "prompt-audit.json")
    require(
        s["complete_dataset"]
        and p["arm"] == name == audit["arm"] == s["arm"]
        and s["inputs"] == 146
        and p["budget"] == budget == s["model_draws"] == audit["neural_draws"]
        and s["slots"] == 4 * budget
        and audit["complete"]
        and audit["repeated_bodies"] == 0
        and p["acgn"] == COMMIT
        and p["seed"] == seed
        and p["allocation_sha256"] == files["allocation.json"]
        and audit["draws_sha256"] == files["draws.jsonl.gz"]
        and all(p[k] == v for k, v in receipts.items()),
        "Subset protocol drift",
    )
    tallies = {k: Counter() for k in inputs}
    bodies = defaultdict(dict)
    keys = {k: set(visited[k]) for k in inputs}
    parents, first, scans = {}, {}, {}
    for d in rows(folder / "draws.jsonl.gz"):
        k = d["input_key"]
        t = tallies[k]
        t["slots"] += 1
        slot = t["slots"]
        neural = d["stage"] == "model"
        require(
            d["id"] == inputs[k]["id"]
            and d["arm"] == name
            and slot == d["residual_slot"]
            and d["ordinal"] == warm[k] + slot
            and neural == neural_slots(allocation[k], 12)[slot - 1],
            "Invalid slot",
        )
        if neural:
            check_neural(d, seed, p["model_metadata"], t, bodies[k])
            if slot == 1:
                first[k] = [
                    d["generation"][key]
                    for key in (
                        "prompt_sha256",
                        "padded_width",
                        "bm25_example_ids",
                        "blocked_tokens_sha256",
                    )
                ]
        else:
            check_symbolic(d, seed)
        scans[k, slot] = d["seed"]
        if d["stage"] != "exhausted":
            n = d["normalized_candidate"]
            require((d["typed"] is True) == (n is not None), "Typed flag drift")
            if n is not None:
                repeat = n in keys[k]
                require(
                    d["first_output"] == (not repeat) and (neural or not repeat),
                    "Subset exclusion failure",
                )
                keys[k].add(n)
                if neural:
                    t["neural_typed"] += 1
                    t["neural_typed_repeats"] += int(repeat)
        if d["discovery"] or d["possible_discovery"]:
            require(
                not d["discovery"] or d["verification"]["pipeline"] == PIPELINE,
                "Wrong CanDis",
            )
            add_claim(d, refs[k], f"{seed}/{name}", claims, surfaces, parents)
    require(
        s["discoveries"] == len(parents)
        and all(
            t["slots"] == 4 * allocation[k] and t["neural_draws"] == allocation[k]
            for k, t in tallies.items()
        ),
        "Truncated subset",
    )
    return tallies, first, scans, files


def ledger(runs):
    from v37_next_search import check_protocol, registration, registry

    inputs, refs, warm, visited, support, receipts = handoff(STUDY)
    verify = verify_arm
    if any(d == DIAGNOSTIC for d, s, a in runs.values()):
        from v37_diagnostic import registration, registry, check_protocol, check_pair

        keep = {r["input_key"] for r in read(ORIGINAL / "unreached-human.json")}
        inputs = {k: r for k, r in inputs.items() if k in keep}
        verify = verify_subset
        for seed in FRESH:
            check_pair(DIAGNOSTIC / f"seed-{seed}")
    data, first, scans, policies, receipted = {}, {}, {}, {}, {}
    claims, surfaces, incidents = defaultdict(dict), {}, []
    for label, (root, seed, name) in runs.items():
        folder = root / f"seed-{seed}" / name
        if root == TRAINED:
            if root not in policies:
                validate(root, PINS[root])
                policies[root] = True
            guard = archived
        else:
            if root not in policies:
                policies[root] = registry(root, registration(root))
            entries, digest = policies[root]

            def guard(root, name, seed, p, receipts, entries=entries, digest=digest):
                check_protocol(
                    root,
                    root / f"seed-{seed}" / name,
                    seed,
                    name,
                    entries[name],
                    digest,
                )

        tally, prompt, plan_seeds, _receipt = verify(
            root,
            name,
            seed,
            inputs,
            refs,
            warm,
            visited,
            receipts,
            claims,
            surfaces,
            check_policy=guard,
            shared=STUDY,
        )
        require(
            first.setdefault("shared", prompt) == prompt
            and scans.setdefault(seed, plan_seeds) == plan_seeds,
            "Different first prompts or seed plan",
        )
        cost = {k: Counter() for k in inputs}
        for d in rows(folder / "draws.jsonl.gz"):
            k = d["input_key"]
            cost[k].update({field: d[field] for field in COSTS})
            if guard_incident(d):
                incidents.append(
                    dict(
                        label=label,
                        slot=d["ordinal"],
                        input_key=k,
                        candidate=d["candidate"],
                        verification=d["verification"],
                    )
                )
        for k in tally:
            tally[k].update(cost[k])
        data[label] = (folder, tally)
        adapter = read(folder / "protocol.json")["model_metadata"]["adapter_sha256"]
        require(
            receipted.setdefault(name, adapter) == adapter,
            "Adapter changed between seeds",
        )
    return (inputs, refs, support, data, claims, surfaces, incidents, receipted)


def proofs(out, inputs, refs, claims, surfaces, incidents, native):
    stress_path = out / "stress.jsonl.gz"
    if native:
        from v37_law_quality import certify, concise

        start = time.monotonic()
        check_native(out, inputs, refs, surfaces)
        elapsed = time.monotonic() - start
    checked, border = check_proof(out, inputs, refs, surfaces)
    check_incidents(out, inputs, incidents, native)
    veto = {
        (r["input_key"], r["normalized_candidate"])
        for r in rows(ORIGINAL / "pairs.jsonl.gz")
        if r["pooled_stress"] not in PASS
    }
    status = {}
    for pair, arms in claims.items():
        k, n = pair
        verdict = pool(checked[k, t["candidate"]]["outcome"] for t in arms.values())
        status[pair] = "counterexample" if pair in veto else verdict
    path = out / "quality.jsonl.gz"
    if native:

        def classify():
            for r in rows(stress_path):
                k, n = r["input_key"], r["normalized_candidate"]
                if status[k, n] not in PASS:
                    continue
                result = certify(
                    inputs[k]["context"], r["source_tree"], r["candidate_tree"]
                )
                yield dict(
                    input_key=k,
                    candidate=r["candidate"],
                    normalized_candidate=n,
                    **concise(result),
                )

        publish_rows(path, classify())
        write(
            out / "timing.json",
            dict(
                native_wall_s=elapsed,
                through_quality_wall_s=time.monotonic() - start,
                cuda_s=0,
            ),
        )
    quality = {(r["input_key"], r["candidate"]): r for r in rows(path)}
    require(
        set(quality)
        == {
            (k, t["candidate"])
            for (k, n), a in claims.items()
            if status[k, n] in PASS
            for t in a.values()
        },
        "Missing or extra quality decisions",
    )
    return status, quality, border


def groups_for(inputs):
    groups = parent_clusters(schedule())
    eligible = set(inputs)
    human = {k for k, r in inputs.items() if r["origin"] == "alloy4fun"}
    return {
        kind: [sorted(set(g) & scope) for g in groups if set(g) & scope]
        for kind, scope in [(True, human), (False, eligible)]
    }


def estimate(table, groups, arms, seeds, contrasts):
    """Paired cluster bootstrap of mean counts, with seeds fixed inside parents."""
    result = {}
    for human, clusters in groups.items():
        fields = [f for f in OUTCOMES if (f in HUMAN) == human]
        n = len(clusters)
        require(n and len(seeds) >= 3, "Insufficient matched support")
        rng = np.random.default_rng(7493)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float64)
        estimates = {}
        for a in arms:
            arr = np.array(
                [
                    [
                        [
                            sum(table[f"{s}/{a}"]["by_input"][k][f] for k in g)
                            for f in fields
                        ]
                        for g in clusters
                    ]
                    for s in seeds
                ]
            )
            estimates[a] = arr
        comparisons = {a: (a, None) for a in arms}
        comparisons.update({a + " minus " + b: (a, b) for a, b in contrasts})
        for label, (a, b) in comparisons.items():
            sample = estimates[a] - (estimates[b] if b else 0.0)
            totals = sample.sum(axis=1)
            values = sample.mean(axis=0)
            dist = weights @ values
            lo, hi = np.percentile(dist, [2.5, 97.5], axis=0)
            for i, f in enumerate(fields):
                result.setdefault(label, {})[f] = dict(
                    mean=float(totals[:, i].mean()),
                    interval95=[float(lo[i]), float(hi[i])],
                    per_seed=totals[:, i].tolist(),
                    parents=n,
                )
    return result


def count_runs(inputs, data, claims, status, quality):
    metrics, curves = {}, []
    human = {k for k, r in inputs.items() if r["origin"] == "alloy4fun"}
    for label, (folder, tallies) in data.items():
        pairs = {
            (k, n): inputs[k]["origin"]
            for (k, n), a in claims.items()
            if label in a and status[k, n] in PASS
        }
        direct = {p for p in pairs if claims[p][label]["stage"] == "model"}
        good = {
            p
            for p in pairs
            if quality[p[0], claims[p][label]["candidate"]]["nontrivial"]
        }
        events, totals = measured_run(folder, pairs)
        clean_events, _ = measured_run(folder, {p: pairs[p] for p in good})
        curves.append(
            dict(label=label, total=totals, surviving=events, clean=clean_events)
        )
        profile = {k: Counter() for k in inputs}
        for k, n in pairs:
            row = profile[k]
            row["pairs"] += 1
            row["human_hits"] = int(k in human)
            row["human_direct"] += int(k in human and (k, n) in direct)
            row["direct"] += int((k, n) in direct)
            row["clean"] += int((k, n) in good)
        for field, axis in zip(
            COSTS, ("wall_s", "sat_calls", "cuda_stream_s"), strict=True
        ):
            fixed = totals[axis] - sum(t[field] for t in tallies.values())
            require(
                fixed >= -1e-5 and (field != "sat_calls" or fixed == 0),
                "Missing resource attribution",
            )
            for k, r in profile.items():
                r[axis] = tallies[k][field] + fixed / len(inputs)
        counts = {f: sum(r[f] for r in profile.values()) for f in OUTCOMES}
        t = sum(tallies.values(), Counter())
        budget = sum(r["draws"] for r in read(folder / "allocation.json"))
        require(
            t["neural_draws"] == budget and t["neural_typed"] > 0, "Incomplete draws"
        )
        metrics[label] = dict(
            by_input=profile,
            **counts,
            typed=t["neural_typed"],
            typed_repeats=t["neural_typed_repeats"],
            typed_rate=t["neural_typed"] / budget,
            typed_repeat_rate=t["neural_typed_repeats"] / t["neural_typed"],
            clean_direct=len(good & direct),
            clean_human_hits=len({k for k, n in good} & human),
            clean_edit_templates=len(
                {
                    quality[p[0], claims[p][label]["candidate"]]["family_id"]
                    for p in good
                }
            ),
        )
    return metrics, curves


def evaluate(study, native=False):
    runs, arms, blocks, contrasts = plan(study)
    out = study / "audit"
    if native:
        require(
            not (study / "SHA256SUMS").exists() and not (out / "SHA256SUMS").exists(),
            "Already sealed",
        )
        out.mkdir(exist_ok=True)
    else:
        validate(out)
    validate(ORIGINAL)
    inputs, refs, support, data, claims, surfaces, incidents, adapters = ledger(runs)
    status, quality, border = proofs(
        out, inputs, refs, claims, surfaces, incidents, native
    )
    metrics, curves = count_runs(inputs, data, claims, status, quality)
    groups = groups_for(inputs)
    estimates = {
        name: estimate(metrics, groups, arms, seeds, contrasts)
        for name, seeds in blocks.items()
    }
    summary = dict(
        adapters=adapters,
        bootstrap=dict(
            seed=7493,
            replicates=10000,
            unit="eligible human parent retaining variants, all seeds and arms",
            coverage="pointwise percentile, conditional on these policies, search seeds and ledger time allocation",
        ),
        sources={
            str(p.relative_to(ROOT)): file_hash(p)
            for p in [
                Path(__file__),
                ROOT / "scripts/v37_law_quality.py",
                ORIGINAL / "SHA256SUMS",
                study / "design.json",
            ]
        },
        verdicts=Counter(status.values()),
        borderline=border,
        incidents=len(incidents),
        estimates=estimates,
        runs={
            k: {a: v for a, v in r.items() if a != "by_input"}
            for k, r in metrics.items()
        },
    )
    pairs = [
        dict(
            input_key=k,
            id=inputs[k]["id"],
            origin=inputs[k]["origin"],
            normalized_candidate=n,
            outside_full_root_menu=n not in support[k],
            pooled_stress=status[k, n],
            arms=arms,
        )
        for (k, n), arms in sorted(claims.items())
    ]
    if native:
        publish_rows(out / "pairs.jsonl.gz", pairs)
        publish_rows(out / "resource-curves.jsonl.gz", curves)
        publish_rows(
            out / "per-input.jsonl.gz",
            [
                dict(label=label, input_key=k, **dict(v))
                for label, m in metrics.items()
                for k, v in m["by_input"].items()
            ],
        )
        write(out / "summary.json", summary)
        seal(out)
    else:
        require(
            read(out / "summary.json") == summary
            and list(rows(out / "pairs.jsonl.gz")) == pairs,
            "Recount disagreement",
        )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path, choices=[UNTUNED, HARD, DIAGNOSTIC])
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    for label, r in evaluate(args.study, args.native)["runs"].items():
        print(label, r)
