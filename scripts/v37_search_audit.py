#!/usr/bin/env python3
"""Independently reconstruct the v3.7 CPU handoff, six paired trajectories and native verdicts."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_pivot32 import (
    decision,
    file_hash,
    indexed,
    payload_hash,
    read,
    require,
    rows,
    write,
)
from escape_baseline import load_draws
from escape_families.cohort import emit_gzip
from escape_families.stress import CARDINALITY_TESTS
from fullmenu406_report import (
    ORIGINS,
    PHASES,
    metrics,
    outcome_labels,
    paired_counts,
    select_phases,
)
from fullmenu406_verify import check_proof
from multiseed_ledger import (
    NAMES,
    SEALED_FILES,
    SEEDS,
    add_claim,
    check_neural,
    check_symbolic,
    derive,
    manifest,
)
from multiseed_verify import path_digest
from v37_audit_native import (
    COMMIT,
    INPUTS,
    PIPELINE,
    ROOT,
    STUDY,
    check_native,
    check_or_write,
    schedule,
)
from v37_recovery_audit import POLICY, RECOVERING_RUNNER, STRICT_RUNNER
from v37_recovery_audit import audit as recovery_audit

FILES = (
    "bounded.jsonl.gz",
    "stress.jsonl.gz",
    "pairs.jsonl.gz",
    "per-input.jsonl.gz",
    "summary.json",
)
ALL_ARMS = tuple(f"{s}/{name}" for s in SEEDS for name in NAMES)
PRIOR = ROOT / "evidence/v3.6/full-menu-multiseed"
DESIGN = "fc852bf24b3dd3c907e08007805ca8b7b0228b4cf75348fc440e5d3091d7b357"


def handoff(root):
    all_inputs = schedule()
    menus = indexed(rows(root / "menus/menus.jsonl.gz"), "input_key")
    refs = read(root / "menus/references.json")
    require(
        set(menus) == set(refs) == set(all_inputs) and len(all_inputs) == 649,
        "Incomplete original cohort",
    )
    manifest(
        root / "menus",
        {
            "summary.json",
            "references.json",
            "reference-proof.jsonl.gz",
            "menus.jsonl.gz",
        },
    )
    manifest(root / "cpu-screen", {"protocol.json", "draws.jsonl.gz", "summary.json"})
    manifest(
        root / "full-root",
        {
            "summary.json",
            "inventory.jsonl.gz",
            "native.jsonl.gz",
            "verified.jsonl.gz",
            "cost.json",
        },
    )
    require(file_hash(root / "design.json") == DESIGN, "Registration changed")
    native_refs = indexed(rows(root / "menus/reference-proof.jsonl.gz"), "input_key")
    require(set(native_refs) == set(refs), "Missing reference evidence")
    for k, proof in native_refs.items():
        source = proof["source"]
        teachers = [t["normalization"] for t in proof["teachers"]]
        require(
            refs[k]["source"] == source["normalized_sha256"]
            and refs[k]["source_ast"] == source["ast_sha256"]
            and {t["normalized_sha256"] for t in teachers} == set(refs[k]["teachers"])
            and teachers
            and all(not t.get("unresolved_obligations") for t in [source, *teachers]),
            "Invalid source or teacher receipt",
        )
    warm = Counter()
    visited = defaultdict(set)
    spellings = defaultdict(set)
    prior_hits = set()
    s, events = load_draws(root / "cpu-screen")
    cpu_protocol = read(root / "cpu-screen/protocol.json")
    require(
        cpu_protocol["acgn"] == COMMIT
        and cpu_protocol["seed"] == 7493
        and cpu_protocol["budget"] == 32
        and cpu_protocol["menu_sha256"] == payload_hash(root / "menus/menus.jsonl.gz")
        and cpu_protocol["references_sha256"]
        == file_hash(root / "menus/references.json")
        and cpu_protocol["schedule_sha256"]
        == payload_hash(INPUTS / "schedules/heldout.jsonl"),
        "Wrong first CPU stage",
    )
    for event in events:
        k = event["input_key"]
        warm[k] += 1
        require(
            event["ordinal"] == warm[k]
            and event["id"] == all_inputs[k]["id"]
            and not event["possible_discovery"],
            "CPU ordinal or unresolved discovery",
        )
        if event["candidate"] is not None:
            spellings[k].add(event["candidate"])
        if event["discovery"]:
            require(
                event["verification"]["pipeline"] == PIPELINE, "Wrong CPU canonicalizer"
            )
            prior_hits.add(k)
        if event["normalized_candidate"] is not None:
            visited[k].add(event["normalized_candidate"])
    require(
        set(warm) == set(all_inputs) and set(warm.values()) == {32},
        "Incomplete CPU stage",
    )
    full = root / "full-root"
    sr = read(full / "summary.json")
    require(
        sr["acgn_commit"] == COMMIT
        and sr["cpu_draws_sha256"] == s["draws_sha256"]
        and sr["references_sha256"] == cpu_protocol["references_sha256"],
        "Wrong supplemental stage",
    )
    checked = {}
    extra_hits = set()
    extras = set()
    capped_keys = {k: set(vals) for k, vals in visited.items()}
    for r in rows(full / "native.jsonl.gz"):
        k, n = r["input_key"], r["normalized_candidate"]
        text = r["candidate"]
        require(
            k not in prior_hits
            and (k, text) not in checked
            and r["decision"] == decision(r, refs[k])
            and r["decision"] in ("rejected", "verified"),
            "Invalid supplemental decision",
        )
        checked[k, text] = n
        warm[k] += 1
        visited[k].add(n)
        if r["decision"] == "verified":
            require(
                r["scope3"]["pipeline"] == PIPELINE, "Wrong supplemental canonicalizer"
            )
            extra_hits.add(k)
            extras.add((k, n, text))
    require(
        extras
        == {
            (r["input_key"], r["normalized_candidate"], t)
            for r in rows(full / "verified.jsonl.gz")
            for t in r["verified_spellings"]
        },
        "Wrong supplemental positives",
    )
    inventory = indexed(rows(full / "inventory.jsonl.gz"), "input_key")
    require(set(inventory) == set(all_inputs) - prior_hits, "Wrong full-root cohort")
    wanted = {}
    for k, batch in inventory.items():
        opts = {o["candidate"]: o for o in batch["options"]}
        require(
            set(opts) == set(menus[k]["keys"])
            and all(
                o["normalized_candidate"] == menus[k]["keys"][t]
                for t, o in opts.items()
            ),
            "Unregistered full-root menu",
        )
        for text, o in opts.items():
            n = o["normalized_candidate"]
            if n is None:
                expected = "untyped"
            elif n == refs[k]["source"]:
                expected = "input_key"
            elif n in refs[k]["teachers"]:
                expected = "teacher_key"
            elif text in spellings[k]:
                expected = "already_evaluated_spelling"
            elif n in capped_keys.get(k, set()):
                expected = "fresh_spelling_of_seen_key"
            else:
                expected = "fresh_key"
            require(o["selection"] == expected, "Wrong root eligibility decision")
            if expected in ("fresh_key", "fresh_spelling_of_seen_key"):
                wanted[k, text] = n
    require(wanted == checked, "Full root failed to visit eligible alternatives")
    inputs = {k: r for k, r in all_inputs.items() if k not in prior_hits | extra_hits}
    h = read(root / "handoff.json")
    require(
        h["acgn_commit"] == COMMIT
        and h["residual"] == len(inputs)
        and h["human_inputs"]
        == sum(r["origin"] == "alloy4fun" for r in inputs.values()),
        "Published handoff counts differ",
    )
    receipts = {
        "cpu_draws_sha256": s["draws_sha256"],
        "cpu_protocol_sha256": s["protocol_sha256"],
        "full_root_native_sha256": file_hash(full / "native.jsonl.gz"),
        "full_root_inventory_sha256": file_hash(full / "inventory.jsonl.gz"),
        "full_root_verified_sha256": file_hash(full / "verified.jsonl.gz"),
        "full_root_summary_sha256": file_hash(full / "summary.json"),
        "full_root_cost_sha256": file_hash(full / "cost.json"),
        "menu_sha256": cpu_protocol["menu_sha256"],
        "references_sha256": cpu_protocol["references_sha256"],
        "schedule_sha256": cpu_protocol["schedule_sha256"],
        "verifier_sha256": cpu_protocol["verifier_sha256"],
        "normalizer_sha256": cpu_protocol["normalizer_sha256"],
    }
    return (
        inputs,
        refs,
        warm,
        visited,
        {k: set(menus[k]["keys"].values()) - {None} for k in inputs},
        receipts,
    )


def allocation(inputs):
    ordered = sorted(inputs, key=lambda k: (derive(7493, "residual-extra-v1", k), k))
    q, r = divmod(5192, len(ordered))
    return {k: q + int(i < r) for i, k in enumerate(ordered)}


def neural_slots(count, smallest):
    groups = min(5, smallest // 2)
    return [True, True, False, False, False, False, False, False] * groups + [
        True,
        False,
        False,
        False,
    ] * (count - 2 * groups)


def transfer_policy(root, name, seed, p, receipts):
    g = p["model_metadata"]
    require(p["registered_protocol_sha256"] == DESIGN, "Wrong transfer registration")
    old = read(PRIOR / f"seed-{seed}" / name / "protocol.json")["model_metadata"]
    forward = (
        "adapter_sha256",
        "adapter_updates",
        "adapter_algorithm",
        "adapter_report_sha256",
        "model_loader_sha256",
        "retrieval",
        "adapter_training_groups",
        "correctness_policy",
        "exclusion",
        "base_revision",
        "base_receipt_sha256",
        "condition",
        "temperature",
        "context",
        "horizon",
        "pivot_reserve",
        "eos_ids",
        "decoder_sha256",
        "retrieval_sha256",
        "prompt_builder_sha256",
    )
    require(
        all(g[f] == old[f] for f in forward) and g["exclusion"] == "all-sampled",
        "Changed comparison settings or checkpoints",
    )
    require(
        g["adapter_sha256"]
        == file_hash(
            ROOT
            / "replication/adapters"
            / ("rloo" if name == "rloo-all" else "escape-rloo")
            / "adapter/adapter_model.safetensors"
        ),
        "Archived model weights changed",
    )
    bank_file = root / "retrieval/training-bank.json"
    bank = read(bank_file)
    parameters = read(root / "design.json")
    require(
        g["adapter_sha256"] == parameters["adapter_sha256"][name]
        and g["bank_report_sha256"] == file_hash(bank_file)
        and g["bank_sha256"] == bank["build_report"]["index_sha256"]
        and g["bank_native_sha256"]
        == bank["native_sha256"]
        == file_hash(root / "retrieval/native.jsonl.gz")
        and bank["bank_gzip_sha256"]
        == file_hash(root / "retrieval/initial-bank.jsonl.gz")
        and bank["heldout_input_or_group_overlap"] == 0
        and bank["acgn"] == COMMIT
        and all(
            bank[k] == receipts[k] for k in ("verifier_sha256", "normalizer_sha256")
        ),
        "Retrieval evidence or registered checkpoint changed",
    )
    runner = p["multiseed_runner_sha256"]
    fallback = g.get("strict_timeout_recovery_sha256")
    require(
        runner in {STRICT_RUNNER, RECOVERING_RUNNER}
        and (not fallback or runner == RECOVERING_RUNNER and fallback == POLICY),
        "Unknown driver or unreviewed timeout recovery",
    )


def verify_arm(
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
    check_policy=None,
    shared=None,
):
    folder = root / f"seed-{seed}" / name
    seal = manifest(folder, SEALED_FILES)
    s, events = load_draws(folder)
    p = read(folder / "protocol.json")
    g = p["model_metadata"]
    require(
        s["complete_dataset"]
        and s["arm"] == name == p["arm"]
        and p["acgn"] == COMMIT
        and p["cohort"] == p["all_residual"] == s["inputs"] == len(inputs)
        and p["seed"] == seed
        and p["allocation_seed"] == 7493
        and p["budget"] == 5192
        and p["cpu_budget"] == 32
        and p["batch_size"] == 8,
        "Different comparison or budget",
    )
    require(
        all(p[f] == val for f, val in receipts.items()),
        "Different inherited surface histories",
    )
    (check_policy or transfer_policy)(root, name, seed, p, receipts)
    runner = p["multiseed_runner_sha256"]
    fallback = g.get("strict_timeout_recovery_sha256")
    prompt = read(folder / "prompt-audit.json")
    require(
        prompt["complete"]
        and prompt["cpu_draws_sha256"] == receipts["cpu_draws_sha256"]
        and prompt["neural_draws"] == 5192
        and prompt["draws_sha256"] == seal["draws.jsonl.gz"]
        and prompt["repeated_bodies"] == 0
        and prompt["arm"] == name,
        "Incomplete prompt replay",
    )
    ordered = read(folder / "allocation.json")
    assigned = allocation(inputs)
    require(
        seal["allocation.json"] == p["allocation_sha256"]
        and [r["input_key"] for r in ordered] == list(inputs)
        and {d["input_key"]: d["draws"] for d in ordered} == assigned
        and all(d["id"] == inputs[d["input_key"]]["id"] for d in ordered),
        "Input order or dose differs",
    )
    plans = {n: neural_slots(n, min(assigned.values())) for n in set(assigned.values())}
    tallies = {k: Counter() for k in inputs}
    bodies = defaultdict(dict)
    keys = {k: set(visited[k]) for k in inputs}
    scans, first, parents = {}, {}, {}
    possible = 0
    arm_id = f"{seed}/{name}"
    for d in events:
        k = d["input_key"]
        slot = d["ordinal"]
        t = tallies[k]
        t["slots"] += 1
        local = t["slots"]
        require(
            d["arm"] == name
            and d["id"] == inputs[k]["id"]
            and local == d["residual_slot"]
            and slot == warm[k] + local
            and local <= 4 * assigned[k],
            "Invalid original-relative ordinal",
        )
        neural = d["stage"] == "model"
        require(
            neural == plans[assigned[k]][local - 1], "Changed neural/mutation cadence"
        )
        if neural:
            check_neural(d, seed, g, t, bodies[k])
            if local == 1:
                z = d["generation"]
                first[k] = [
                    z[f]
                    for f in (
                        "prompt_sha256",
                        "padded_width",
                        "bm25_example_ids",
                        "blocked_tokens_sha256",
                    )
                ]
        else:
            check_symbolic(d, seed)
        scans[k, local] = d["seed"]
        if d["stage"] != "exhausted":
            n = d["normalized_candidate"]
            require((d["typed"] is True) == (n is not None), "Wrong typed gate")
            if n is not None:
                repeated = n in keys[k]
                require(
                    d["first_output"] == (not repeated) and (neural or not repeated),
                    "Previously tried symbolic key or incorrect typed repeat",
                )
                keys[k].add(n)
                if neural:
                    t["neural_typed"] += 1
                    t["neural_typed_repeats"] += int(repeated)
        if d["discovery"] or d["possible_discovery"]:
            if d["discovery"]:
                require(
                    d["verification"]["pipeline"] == PIPELINE,
                    "Wrong canonicalization version",
                )
            add_claim(d, refs[k], arm_id, claims, surfaces, parents)
            possible += int(d["possible_discovery"])
    require(
        {k: c["neural_draws"] for k, c in tallies.items()} == assigned
        and all(c["slots"] == 4 * assigned[k] for k, c in tallies.items())
        and sum(assigned.values()) == s["model_draws"] == 5192
        and s["slots"] == 20768
        and s["discoveries"] == len(parents)
        and s["inputs_hit"] == len({k for k, slot in parents})
        and s["possible"] == possible,
        "Unmatched budget or discovery totals",
    )
    return (
        tallies,
        first,
        scans,
        {
            "files": seal,
            "bank_sha256": g["bank_sha256"],
            "runtime": {
                "policy_sha256": g["policy_sha256"],
                "packages": g["packages"],
                "cuda_runtime": g["cuda_runtime"],
                "gpu": g["gpu"],
                "sources": p["source_sha256"],
            },
            "registered_runner_sha256": runner,
            "strict_timeout_recovery_sha256": fallback,
            "handoff_sha256": file_hash((shared or root) / "handoff.json"),
        },
    )


def summarize(inputs, claims, stress, tallies, support):
    pairs = {}
    for p, traces in sorted(claims.items()):
        k, n = p
        evidence = {
            v["candidate"]: stress[k, v["candidate"]]["outcome"]
            for v in traces.values()
        }
        pairs[p] = {
            "input_key": k,
            "id": inputs[k]["id"],
            "origin": inputs[k]["origin"],
            "normalized_candidate": n,
            "outside_full_root_menu": n not in support[k],
            "pooled_stress": outcome_labels(evidence.values()),
            "distinct_credited_spellings": len(evidence),
            "arms": {},
        }
    for p, traces in claims.items():
        k, n = p
        for label, trace in traces.items():
            ancestors = trace["ancestors"]
            bad = [
                v["slot"]
                for v in ancestors
                if pairs[k, v["normalized_candidate"]]["pooled_stress"]
                == "counterexample"
            ]
            pairs[p]["arms"][label] = dict(
                **trace,
                credited_surface_stress=stress[k, trace["candidate"]]["outcome"],
                refuted_ancestor_slots=bad,
            )
    populations = {
        o: {k for k, r in inputs.items() if o == "all" or r["origin"] == o}
        for o in ORIGINS
    }
    arms = {a: {} for a in ALL_ARMS}
    by_key = {k: {a: dict(tallies[a][k]) for a in ALL_ARMS} for k in inputs}
    paired = {}
    for phase in PHASES:
        kept = {
            label: {
                p
                for p, r in pairs.items()
                if label in r["arms"] and phase in select_phases(r["pooled_stress"])
            }
            for label in ALL_ARMS
        }
        paired[phase] = {}
        for seed in SEEDS:
            control, escape = (kept[f"{seed}/{arm}"] for arm in NAMES)
            paired[phase][seed] = {
                o: paired_counts(
                    {p for p in control if p[0] in sub},
                    {p for p in escape if p[0] in sub},
                )
                for o, sub in populations.items()
            }
        for a, positives in kept.items():
            counts = Counter(k for k, n in positives)
            for k in inputs:
                by_key[k][a][phase] = counts[k]
            arms[a][phase] = {
                o: metrics(sub, {p for p in positives if p[0] in sub}, a, pairs)
                for o, sub in populations.items()
            }
    for a in ALL_ARMS:
        arms[a]["search"] = {}
        for o, sub in populations.items():
            acc = Counter()
            for k in sub:
                acc.update(tallies[a][k])
            t = acc["neural_typed"]
            n = acc["neural_draws"]
            repeat = acc["neural_typed_repeats"]
            arms[a]["search"][o] = {
                "slots": acc["slots"],
                "neural_draws": n,
                "neural_typed": t,
                "normalized_repeats_among_typed_neural": repeat,
                "typed_neural_rate": t / n if n else None,
                "typed_neural_repeat_rate": repeat / t if t else None,
            }
    people = [
        {
            "input_key": k,
            "id": inputs[k]["id"],
            "origin": inputs[k]["origin"],
            "arms": c,
        }
        for k, c in sorted(by_key.items())
    ]
    return (
        list(pairs.values()),
        people,
        {
            "population": {o: len(s) for o, s in populations.items()},
            "arms": arms,
            "seed_paired": {str(s): {p: paired[p][s] for p in PHASES} for s in SEEDS},
        },
    )


def audit(root, out, native, *, shared=None, check_policy=None):
    inputs, refs, warm, visited, support, receipts = handoff(shared or root)
    claims = defaultdict(dict)
    surfaces = {}
    tallies = {}
    arm_files = {}
    first = None
    paths = {}
    for seed in SEEDS:
        previous = None
        for name in NAMES:
            label = f"{seed}/{name}"
            tally, prompts, draws, details = verify_arm(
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
                check_policy=check_policy,
                shared=shared,
            )
            require(
                first is None or first == prompts,
                "Initial BM25 or prompt differs across arms",
            )
            require(
                previous is None or previous == draws,
                "Unmatched search streams between arms",
            )
            if first is None:
                first = prompts
            if previous is None:
                previous = draws
            tallies[label] = tally
            arm_files[label] = details
        require(
            all(
                set(previous) == set(old)
                and all(previous[k] != v for k, v in old.items())
                for old in paths.values()
            ),
            "Repeated random streams across seeds",
        )
        paths[seed] = previous
    require(
        len({d["bank_sha256"] for d in arm_files.values()}) == 1,
        "Changed shared retrieval bank",
    )
    first_run = arm_files[ALL_ARMS[0]]
    require(
        all(d["runtime"] == first_run["runtime"] for d in arm_files.values()),
        "Changed GPU, decoder or search software during the comparison",
    )
    out.mkdir(exist_ok=True, parents=True)
    incident = root / "recovery/7495-rloo-independent-witness.json"
    recovery_sha = None
    if incident.exists():
        recovered = recovery_audit(root)
        receipt = root / "recovery/7495-rloo-prefix-comparison.json"
        if native and out == root / "audit":
            write(receipt, recovered)
        elif receipt.exists() or not native:
            require(
                read(receipt) == recovered,
                "Recovery prefix or registered counterexample changed",
            )
        if receipt.exists():
            recovery_sha = file_hash(receipt)
    if native:
        check_native(out, inputs, refs, surfaces)
    else:
        check_or_write(out, FILES, False)
    stress, borderline = check_proof(out, inputs, refs, surfaces)
    pairs, people, summary = summarize(inputs, claims, stress, tallies, support)
    grid = {}
    for i, (sc, bw) in enumerate(CARDINALITY_TESTS):
        c = Counter(v["checks"][i] for v in stress.values() if v["checks"])
        grid[f"{sc}/{bw}"] = {
            k: c[k] for k in ("counterexample", "unsat", "timeout", "worker_failure")
        }
    summary.update(
        acgn=COMMIT,
        pipeline=PIPELINE,
        handoff=receipts,
        recovery_audit_sha256=recovery_sha,
        arm_files=arm_files,
        unique_submitted_exact_surfaces=len(surfaces),
        unique_credited_exact_surfaces=len(stress),
        distinct_normalized_pairs_all_arms=len(pairs),
        borderline=borderline,
        stress_surfaces=dict(Counter(v["outcome"] for v in stress.values())),
        fresh_pair_stress=dict(Counter(r["pooled_stress"] for r in pairs)),
        stress_queries_by_bound=grid,
        seed_path_sha256={str(s): path_digest(path) for s, path in paths.items()},
        bounded_sha256=file_hash(out / "bounded.jsonl.gz"),
        stress_sha256=file_hash(out / "stress.jsonl.gz"),
    )
    if native:
        emit_gzip(out / "pairs.jsonl.gz", pairs)
        emit_gzip(out / "per-input.jsonl.gz", people)
        write(out / "summary.json", summary)
    else:
        require(
            read(out / "summary.json") == summary
            and list(rows(out / "pairs.jsonl.gz")) == pairs
            and list(rows(out / "per-input.jsonl.gz")) == people,
            "Fresh offline report disagrees",
        )
    check_or_write(out, FILES, native)
    print(
        f"Verified {len(surfaces)} submitted surfaces for {len(inputs)} original predicates under {PIPELINE}"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=STUDY)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--native", action="store_true")
    args = cli.parse_args()
    audit(args.root, args.output or args.root / "audit", args.native)
