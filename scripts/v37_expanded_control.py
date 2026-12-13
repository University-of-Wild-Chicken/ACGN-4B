"""Frozen v3.7 expanded symbolic control over the 409 original CPU misses.

Use the exact expert exploration scheduler and qualification code. No model runs,
training inputs, retrieval, demonstration ranking or target-count filters.
The coverage ledger is intentionally broader than the scored search.
"""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from audit_pivot32 import ROOT, decision, file_hash, indexed, read, require, rows, write
from rl.equality_explorer.mutation_membership import normalize_menu
import v37_hard_experts as expert

OUT = ROOT / "evidence/v3.7/expanded-control"
SHARDS = 6
EXPERT_PIN = "c79654c2a4cba53e90c04387292c4f9d8806504737ae929556558b2e5ca1c105"
BOUNDED = {"verified", "stress_veto", "quality_veto"}


def cohort():
    import v37_audit_native as native
    from v37_search_audit import handoff
    from v37_next_native import PINS, validate

    validate(native.STUDY, PINS[native.STUDY])
    inputs, refs, _, _, _, receipts = handoff(native.STUDY)
    menus = indexed(rows(native.STUDY / "menus/menus.jsonl.gz"), "input_key")
    require(
        len(inputs) == 409 and sum(r["origin"] == "alloy4fun" for r in inputs.values()) == 217,
        "Wrong residual cohort",
    )
    batch = []
    for k, row in sorted(inputs.items()):
        require(not menus[k]["raw_unresolved"], "Unresolved original root menu")
        ref = refs[k]
        batch.append(
            (
                dict(
                    **row,
                    source_norm=ref["source"],
                    source_ast=ref["source_ast"],
                    teacher_keys=ref["teachers"],
                    candidate_keys=[],
                ),
                menus[k],
            )
        )
    return batch, receipts


def registration(receipts):
    import v37_audit_native as native
    from v37_next_native import validate

    archive = native.STUDY.parent / "hard-experts"
    validate(archive, EXPERT_PIN)
    spec = read(archive / "design.json")
    require(
        all(file_hash(ROOT / p) == h for p, h in spec["code_sha256"].items()),
        "Expert generator or shared dependencies changed",
    )
    require(
        (list(expert.SEEDS), expert.BUDGET) == (spec["seeds"], spec["budget"]), "Search settings drift"
    )
    scripts = (
        "v37_expanded_control.py",
        "v37_search_audit.py",
        "instrumentation/SatCounter.java",
        "instrumentation/CounterProbe.java",
    )
    return dict(
        commit=native.COMMIT,
        pipeline=native.PIPELINE,
        expert_manifest_sha256=EXPERT_PIN,
        expert_source=spec["code_sha256"],
        cpu_handoff=receipts,
        sources={f"scripts/{s}": file_hash(ROOT / "scripts" / s) for s in scripts},
        inputs=409,
        human=217,
        model=None,
        adapter_sha256=None,
        cuda_stream_s=0,
        seeds=list(expert.SEEDS),
        budget=expert.BUDGET,
        shards=SHARDS,
        horizon_including_eos=expert.LIMIT,
        selection="Use the sealed expert explore and scorer on all 409 frozen v3.7 misses. Empty neural "
        "proposals, empty initial frontier and no training eligibility filters. No demonstrations. "
        "Across three successive seeded orders share the attempted spellings and visited keys. "
        "Each order ends on two promoted pivots, six slots or exhaustion. Keep the original "
        "optional collapse probes. The three passes are one search, not independent replicates.",
        inventory="Separately normalize every expansion from the source, every generated child of every "
        "promoted pivot including discarded queues, and any constructed collapse-probe list. "
        "Include unscored, repeated, oversized, teacher and source spellings, irrespective of "
        "verification. Record exact spellings once per input with every generator path. "
        "Retain literal keys and ASTs with unresolved obligations in coverage. Never count them as "
        "verified outputs. Use the union with the ordinary root menu when measuring strict novelty.",
        verification="Keep every distinct nonteacher off-root bounded hit before demonstration filters. "
        "Fresh CanDis v3.7 and SAT4J at 3/3,4/4,5/4 on original endpoints. Any # in either "
        "resolved endpoint also requires 8/3,8/4,16/4. Pool counterexamples per input/key. "
        "Exclude all vetoed pairs, then apply the sealed Phase 1 Z3 quality definition. "
        "All timeout handling follows v37_timeout. Unresolved replay checks stop publication.",
        costs="CPU worker wall and metered SAT4J curves separately mark scheduled search, enumeration, "
        "and independent replay. Concurrent workers overlap. No language-model weights loaded.",
    )


def generated_paths(row, menu, history):
    """Reconstruct every materialized option list, including tails after early stopping."""
    source = row["source"]
    paths = defaultdict(list)

    def add(text, rule, parent, stage, seed, slot):
        paths[text].append(dict(rule=rule, parent=parent, stage=stage, seed=seed, slot=slot))

    for text, rule in expert.expansions(row["context"], source):
        add(text, rule, source, "root", None, None)
    promoted = [d for d in history if d["status"] == "verified"]
    for d in promoted:
        parent = d["candidate"]
        for text in expert.proposal_candidates(parent, limit=32):
            add(text, "symbolic", parent, "pivot", d["seed"], d["slot"])
        for text, rule in expert.expansions(row["context"], parent):
            add(text, rule, parent, "pivot", d["seed"], d["slot"])
    if len(promoted) >= 2 and not any(
        d["status"] == "collapsed" and d["rule"] != "collapse-probe" for d in history
    ):
        for slot, text in enumerate([*menu["uniform32"][:3], f"not (not ({source}))"], 1):
            add(text, "collapse-probe", source, "fallback", None, slot)
    require(
        all(
            any(p["rule"] == d["rule"] and p["parent"] == d["parent"] for p in paths[d["candidate"]])
            for d in history
        ),
        "Attempt not generated by frozen scheduler",
    )
    return paths


def enumerate_input(row, menu, history, work, fits):
    """Do not let eligibility, solver failure or missing hits shrink the search dictionary."""
    import v37_audit_native as native
    from v37_timeout import checked_with_counterexample

    norm, strict, _ = work
    attempted = indexed(history, "candidate")
    paths = generated_paths(row, menu, history)
    untyped = {}

    def rejected(text):
        v = (
            attempted[text]["verification"]
            if text in attempted
            else checked_with_counterexample(strict, row, text, native.SEMANTIC)
        )
        untyped[text] = v["status"]
        return v

    receipts = {}

    def normalize(context, text):
        result = norm.normalize(context, text)
        receipts[text] = result
        return result

    keys, unresolved = normalize_menu(paths, row["context"], normalize, rejected)
    # The original scorer excludes unresolved proofs before rank or credit.
    # Coverage must conservatively retain their unchanged keys and literal ASTs.
    require(
        not any(t in attempted and attempted[t]["status"] in BOUNDED for t in unresolved),
        "Unresolved normalization used as a verified rewrite",
    )
    for text, origins in sorted(paths.items()):
        d = attempted.get(text)
        n = keys[text]
        if d:
            require(
                "normalized_candidate" not in d or d["normalized_candidate"] == n,
                "Search and census normalizations disagree",
            )
        yield dict(
            input_key=row["input_key"],
            id=row["id"],
            origin=row["origin"],
            candidate=text,
            normalized_candidate=n,
            candidate_ast_sha256=receipts.get(text, {}).get("ast_sha256"),
            unresolved_obligations=receipts.get(text, {}).get("unresolved_obligations", []),
            untyped_status=untyped.get(text),
            fits=fits(text),
            root=any(p["stage"] == "root" for p in origins),
            attempted=d is not None,
            status=d["status"] if d else "unscored",
            paths=origins,
        )


def check_schedule(row, menu, history, items):
    """Independently rerun exact proposal ordering with archived, typed feedback."""
    queued = deque(history)
    lookup = indexed(items, "candidate")
    paths = generated_paths(row, menu, history)
    require(set(lookup) == set(paths), "Incomplete proposal universe")
    attempted = indexed(history, "candidate")
    for text, p in paths.items():
        item = lookup[text]
        require(
            item["paths"] == p
            and item["input_key"] == row["input_key"]
            and (
                not item["unresolved_obligations"]
                or (item["candidate_ast_sha256"] and item["status"] not in BOUNDED)
            )
            and item["root"] == any(a["stage"] == "root" for a in p)
            and item["attempted"] == (text in attempted)
            and item["status"] == attempted.get(text, {}).get("status", "unscored")
            and (
                item["normalized_candidate"] is not None
                or item["untyped_status"] in {"TYPE_ERROR", "INVALID_PREDICATE"}
            ),
            "Missing or altered generated spelling",
        )

    def submit(candidate, rule, parent, seed, slot):
        item = queued.popleft()
        require(
            (candidate, rule, parent, seed, slot)
            == tuple(item[f] for f in ("candidate", "rule", "parent", "seed", "slot")),
            "Seeded attempt order drift",
        )
        if item["status"] in BOUNDED:
            n = lookup[candidate]["normalized_candidate"]
            require(
                n == item["normalized_candidate"]
                and n not in menu["keys"].values()
                and parent == item["parent"]
                and rule != "collapse-probe",
                "Invalid root or claim",
            )
            ref = dict(source=row["source_norm"], teachers=row["teacher_keys"])
            require(
                decision(
                    dict(
                        scope3=item["verification"],
                        scopes4_5=item["scopes4_5"],
                        unresolved=[],
                        normalized_candidate=n,
                    ),
                    ref,
                )
                == "verified",
                "Invalid original bounded decision",
            )
        return item

    expert.explore(row, menu, [], lambda t: lookup[t]["fits"], submit)
    require(not queued, "Extra proposals outside seeded replay")


def adjudicate(folder, inputs, records, run):
    """Replay every bounded hit, including quality rejects and cardinality vetoes."""
    import v37_audit_native as native
    from v37_next_native import PASS, pool
    from v37_timeout import checked_with_counterexample
    from v37_hard_screen import references
    from fullmenu406_verify import check_proof
    from v37_law_quality import certify, concise

    surfaces, expected = {}, {}
    refs = references(inputs.values())
    for r in records:
        k = r["input_key"]
        for i, d in enumerate(r["history"], 1):
            if d["status"] in BOUNDED:
                key = (k, d["candidate"])
                require(key not in expected, "Repeated claim")
                surfaces[key] = dict(
                    key=d["normalized_candidate"], claims={"expanded": [dict(status="verified", slot=i)]}
                )
                expected[key] = d
    if run:
        folder.mkdir()
        with patch.object(native, "checked_native", checked_with_counterexample):
            native.check_native(folder, inputs, refs, surfaces)
    checked, borderline = check_proof(folder, inputs, refs, surfaces)
    require(
        not borderline and all(i["outcome"] != "inconclusive" for i in checked.values()),
        "Inconclusive independent replay",
    )
    for x in rows(folder / "bounded.jsonl.gz"):
        original = expected[x["input_key"], x["candidate"]]["verification"]
        v = x["scope3"]
        require(
            v["pipeline"] == native.PIPELINE
            and all(
                v[k] == original[k]
                for k in (
                    "source_canonical",
                    "candidate_canonical",
                    "source_ast_sha256",
                    "candidate_ast_sha256",
                )
            ),
            "Changed AST or canonical form",
        )
    out = defaultdict(list)
    for x in rows(folder / "stress.jsonl.gz"):
        k, text = x["input_key"], x["candidate"]
        d = expected[k, text]
        tag = checked[k, text]["outcome"]
        require((tag in PASS) == (d["status"] != "stress_veto"), "Changed stress verdict")
        if tag in PASS:
            q = d["quality"]
            require((d["status"] == "verified") == q["nontrivial"], "Quality mismatch")
            if run:
                require(
                    q == concise(certify(inputs[k]["context"], x["source_tree"], x["candidate_tree"])),
                    "Independent Z3 classifier changed",
                )
        out[k, x["normalized_candidate"]].append((tag, d))
    result = []
    for (k, n), aliases in sorted(out.items()):
        label = pool([tag for tag, _ in aliases])
        require(len(aliases) == 1, "Frozen scorer should visit each normalized hit only once")
        d = aliases[0][1]
        r = inputs[k]
        result.append(
            dict(
                input_key=k,
                normalized_candidate=n,
                candidate=d["candidate"],
                id=r["id"],
                origin=r["origin"],
                rule=d["rule"],
                parent=d["parent"],
                stage="root" if d["parent"] == r["source"] else "pivot",
                seed=d["seed"],
                slot=d["slot"],
                pooled_stress=label,
                nontrivial=label in PASS and d["quality"]["nontrivial"],
                quality=d.get("quality"),
            )
        )
    return result


def run_shard(folder, batch, pin, base):
    import v37_audit_native as native
    from v37_next_native import validate, seal
    from v37_hard_screen import trace_failures
    from frontier_feedback_audit import replay_tokenizer
    from frontier_meter import meter

    inputs = {r["input_key"]: r for r, _ in batch}
    receipt = dict(design=pin, keys=list(inputs))
    if (folder / "SHA256SUMS").exists():
        validate(folder)
        require(read(folder / "receipt.json") == receipt, "Shard binding changed")
        return read(folder / "cost.json")
    folder.mkdir()
    write(folder / "receipt.json", receipt)
    started = time.monotonic()
    tokenizer, stops = replay_tokenizer(base)

    @lru_cache(maxsize=65536)
    def fits(text):
        return expert.length_ok(tokenizer, stops, text)

    records, incidents, curve = [], [], []
    slots, hits = 0, 0
    with TemporaryDirectory() as tmp, meter(tmp, native.RELEASE) as snapshot, trace_failures(incidents):
        Path(tmp, "observations/jdk.compiler").mkdir()

        def tick(phase):
            curve.append(
                dict(
                    phase=phase,
                    inputs=len(records),
                    attempts=slots,
                    provisional_promotions=hits,
                    wall_s=time.monotonic() - started,
                    cuda_stream_s=0,
                    **snapshot(),
                )
            )

        with native.workers() as work, native.term_worker(Path(tmp)) as request:
            for r, menu in batch:
                score = expert.scorer(r, menu, work, request, set())
                history = expert.explore(r, menu, [], fits, score)
                records.append(dict(input_key=r["input_key"], history=history))
                slots += len(history)
                hits += sum(d["status"] == "verified" for d in history)
                tick("search")
                if len(records) % 20 == 0:
                    print(folder.name, curve[-1], flush=True)
            native.publish_rows(folder / "ledger.jsonl.gz", records)
            native.publish_rows(
                folder / "generated.jsonl.gz",
                (
                    item
                    for (r, m), rec in zip(batch, records, strict=True)
                    for item in enumerate_input(r, m, rec["history"], work, fits)
                ),
            )
            tick("coverage")
        pairs = adjudicate(folder / "audit", inputs, records, True)
        tick("independent-replay")
    native.publish_rows(folder / "incidents.jsonl.gz", incidents)
    native.publish_rows(folder / "curves.jsonl.gz", curve)
    native.publish_rows(folder / "pairs.jsonl.gz", pairs)
    cost = dict(**curve[-1], incidents=len(incidents))
    write(folder / "cost.json", cost)
    seal(folder)
    return cost


def counts(records):
    return dict(
        pairs=len(records),
        inputs=len({r["input_key"] for r in records}),
        human_pairs=sum(r["origin"] == "alloy4fun" for r in records),
        human_inputs=len({r["input_key"] for r in records if r["origin"] == "alloy4fun"}),
    )


def reduce_control(out, batches, publish):
    import v37_audit_native as native
    from v37_next_native import PASS, validate
    from frontier_meter import FIELDS

    pin = file_hash(out / "design.json")
    generated, pairs, costs, curves = [], [], [], []
    stages = defaultdict(Counter)
    attempts = Counter()
    for i, batch in enumerate(batches):
        folder = out / "shards" / f"{i:02d}"
        validate(folder)
        inputs = {r["input_key"]: r for r, _ in batch}
        require(
            read(folder / "receipt.json") == dict(design=pin, keys=list(inputs)), "Missing shard input"
        )
        records = list(rows(folder / "ledger.jsonl.gz"))
        local = defaultdict(list)
        for item in rows(folder / "generated.jsonl.gz"):
            local[item["input_key"]].append(item)
            generated.append(item)
        require(set(local) <= set(inputs), "Unexpected proposal input")
        for (r, m), rec in zip(batch, records, strict=True):
            require(rec["input_key"] == r["input_key"], "Missing ordered input")
            check_schedule(r, m, rec["history"], local[r["input_key"]])
            attempts.update(d["status"] for d in rec["history"])
        verified = adjudicate(folder / "audit", inputs, records, False)
        require(verified == list(rows(folder / "pairs.jsonl.gz")), "Shard pair drift")
        pairs.extend(verified)
        cost = read(folder / "cost.json")
        curve = list(rows(folder / "curves.jsonl.gz"))
        require(
            len(curve) == len(inputs) + 2
            and all(
                a[k] <= b[k]
                for a, b in zip(curve, curve[1:])
                for k in ("wall_s", "inputs", "attempts", *FIELDS)
            )
            and sum(1 for _ in rows(folder / "incidents.jsonl.gz")) == cost["incidents"]
            and all(cost[k] == v for k, v in curve[-1].items()),
            "Resource counter drift",
        )
        previous = Counter()
        for item in curve[-3:]:
            cumulative = Counter({k: item[k] for k in FIELDS})
            stages[item["phase"]].update(cumulative - previous)
            previous = cumulative
        curves.extend(dict(shard=i, **t) for t in curve)
        costs.append(dict(shard=i, **cost))
    generated.sort(key=lambda r: (r["input_key"], r["candidate"]))
    pairs.sort(key=lambda r: (r["input_key"], r["normalized_candidate"]))
    require(
        len(pairs) == len({(r["input_key"], r["normalized_candidate"]) for r in pairs})
        and len(pairs) == sum(attempts[t] for t in BOUNDED),
        "Missing or duplicate normalized key",
    )
    passed = [r for r in pairs if r["pooled_stress"] in PASS]
    promoted = [r for r in passed if r["nontrivial"]]
    require(len(promoted) == attempts["verified"], "Promoted discoveries failed replay")

    def unique(items):
        return len(
            {
                (r["input_key"], r["normalized_candidate"])
                for r in items
                if r["normalized_candidate"] is not None
            }
        )

    summary = dict(
        inputs=sum(len(b) for b in batches),
        statuses=attempts,
        scored_spellings=sum(attempts.values()),
        generated_spellings=len(generated),
        normalized_generated_pairs=unique(generated),
        coverage_unresolved=sum(bool(r["unresolved_obligations"]) for r in generated),
        coverage_unresolved_inputs=len(
            {r["input_key"] for r in generated if r["unresolved_obligations"]}
        ),
        generated_untyped=sum(r["normalized_candidate"] is None for r in generated),
        normalized_expanded_root=unique(r for r in generated if r["root"]),
        normalized_scored=unique(r for r in generated if r["attempted"]),
        pooled_stress=Counter(r["pooled_stress"] for r in pairs),
        survived=counts(passed),
        nontrivial=counts(promoted),
        nontrivial_by_stage={
            stage: counts([r for r in promoted if r["stage"] == stage]) for stage in ("root", "pivot")
        },
        nontrivial_by_pass={
            str(seed): counts([r for r in promoted if r["seed"] == seed]) for seed in expert.SEEDS
        },
        incidence=sum(c["incidents"] for c in costs),
        sat_calls=sum(c["sat_calls"] for c in costs),
        measured_by_phase=stages,
        cuda_stream_s=0,
    )
    for name, data in (("generated", generated), ("pairs", pairs), ("resource-curves", curves)):
        p = out / (name + ".jsonl.gz")
        if publish:
            native.publish_rows(p, data)
        else:
            require(all(r == s for r, s in zip(data, rows(p), strict=True)), name + " mismatch")
    if publish:
        write(out / "summary.json", summary)
    else:
        require(read(out / "summary.json") == summary, "Metric drift")
    return summary


def report(summary, elapsed):
    all_, kept = summary["survived"], summary["nontrivial"]
    return f"""# Expanded symbolic search on CanDis v3.7 misses

All 409 predicates, including 217 human predicates, came from the sealed CPU handoff. This run used the frozen expert generator with zero model proposals. It loaded the pinned tokenizer only to reproduce the 96-token eligibility test. The three ordered seeded passes share history, so their counts describe stages of one search. The budget, stopping rules and fallback probes follow expert generation. They differ from a 5,192-draw neural run.

| After independent replay | Distinct pairs | Inputs | Human pairs | Human inputs |
|---|---:|---:|---:|---:|
| Native and stress checks | {all_['pairs']} | {all_['inputs']} | {all_['human_pairs']} | {all_['human_inputs']} |
| Also passed the Phase 1 Z3 and artifact filter | {kept['pairs']} | {kept['inputs']} | {kept['human_pairs']} | {kept['human_inputs']} |

The scheduled search scored {summary['scored_spellings']} spellings. Including unscored options, the coverage census found {summary['normalized_generated_pairs']} distinct normalized input-candidate pairs. {summary['normalized_expanded_root']} came from exhaustive enumeration of the generator's one-step root identities. An additional {summary['generated_untyped']} untyped surfaces had no normalized key. {summary['coverage_unresolved']} generated spellings on {summary['coverage_unresolved_inputs']} inputs had unresolved simplification obligations. Their returned keys and literal AST hashes remain in coverage. None can earn credit.

## Strict novelty

Use every non-null (input_key, normalized_candidate) in generated.jsonl.gz, including failed attempts, overlength outputs, and unvisited queue tails. Also exclude the original frozen menu for the same input. Each spelling lists all paths that generated it. Unscored options are normalized for coverage only and carry no discovery claim. The complete source expansion and the exact child lists built after each promotion are covered. The search did not enumerate descendants of unselected candidates, alternative seed schedules or arbitrary-depth compositions. Absence from this finite union does not establish that a symbolic method could never derive a rewrite.

The pairs ledger includes every off-menu bounded hit, even vetoes. Only pooled_stress values outside_selection and passed_all_stress_bounds survive. The nontrivial field additionally requires the frozen law-quality filter. Scope and stress evidence, including concrete counterexamples if present, is under each shard's audit directory. No demonstrations were selected or trained.

## Cost and reproduction

Wall time for execution and reduction was {elapsed:.1f} seconds, with {summary['sat_calls']} measured SAT4J calls and zero CUDA seconds. Curves are cumulative per worker shard. The coverage census and independent replay are separate from the scheduled search. Costs exclude the prior CPU handoff. Concurrent shard times overlap.

Use the model environment with the pinned Z3 bindings and PYTHONPATH=.:scripts. Run python scripts/v37_expanded_control.py for offline replay. Add --native --out build/replayed-expanded --jobs 2 with the pinned v3.7 workers and tokenizer for a new measurement.
"""


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--base", type=Path, default=expert.BASE)
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    from v37_next_native import seal, validate

    os.environ.update(TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
    out = args.out.resolve()
    records, receipts = cohort()
    design = registration(receipts)
    batches = [records[i::SHARDS] for i in range(SHARDS)]
    if args.native:
        require(
            0 < args.jobs <= SHARDS and not (out / "SHA256SUMS").exists(),
            "Invalid parallelism or sealed output",
        )
        (out / "shards").mkdir(parents=True, exist_ok=True)
        if (out / "design.json").exists():
            require(read(out / "design.json") == design, "Study registration changed")
        else:
            write(out / "design.json", design)
        pin = file_hash(out / "design.json")
        print("Registered", pin, flush=True)
        started = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.jobs) as workers:
            tasks = [
                workers.submit(run_shard, out / "shards" / f"{i:02d}", batch, pin, args.base)
                for i, batch in enumerate(batches)
            ]
            for task in as_completed(tasks):
                print("Completed", task.result(), flush=True)
        summary = reduce_control(out, batches, True)
        elapsed = time.monotonic() - started
        write(out / "timing.json", dict(elapsed_s=elapsed, jobs=args.jobs, cuda_stream_s=0))
        (out / "README.md").write_text(report(summary, elapsed))
        seal(out)
    else:
        validate(out)
        require(read(out / "design.json") == design, "Registration mismatch")
        summary = reduce_control(out, batches, False)
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
