"""Two-stage frozen v3.7 CPU screen on all non-embargoed training inputs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import json
import shutil
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

from audit_pivot32 import (
    ROOT,
    decision,
    eligible_at_three,
    file_hash,
    indexed,
    payload_hash,
    read,
    require,
    rows,
    write,
)
from frontier_meter import meter
from full_menu_screen import rejected_draw
from fullmenu406_verify import check_proof
from residual_search import BUDGET, Screen, WARM_FIELDS, allocate
from rl.equality_explorer.mutation_membership import normalize_menu
from rl.equality_explorer.open_novelty import INFRA
import v37_audit_native as native
import v37_cpu as cpu
import v37_embargo as embargo
from v37_next_native import PASS, pool, seal, validate
from v37_timeout import checked_with_counterexample, guard_frontier

OUT = cpu.STUDY.parent / "hard-screen"
REFERENCE = embargo.OUT / "training-reference-proof.jsonl.gz"
SHARDS = 24
PUBLISH = native.publish_rows


def training_rows():
    """One source per contextual key. Bind the ordered list of *all* teacher records."""
    embargo.check()
    groups = embargo.split(rows(embargo.DATA), native.schedule())
    inputs = {}
    for p in rows(REFERENCE):
        key = p["input_key"]
        row = groups[key][0]
        require(key not in inputs and row["id"] == p["id"] and row["split"] == "train", "Ambiguous key")
        inputs[key] = dict(
            input_key=key,
            members=p["members"],
            member_groups=sorted({x["group"] for x in groups[key]}),
            source_norm=p["source"]["normalized_sha256"],
            source_ast=p["source"]["ast_sha256"],
            teacher_keys=sorted({t["normalization"]["normalized_sha256"] for t in p["teachers"]}),
            **{f: row[f] for f in ("id", "split", "family", "group", "origin", "source", "context")},
        )
    require(len(inputs) == 3568 and sum(len(r["members"]) for r in inputs.values()) == 3708, "Train coverage")
    return inputs


def references(records):
    return {
        r["input_key"]: dict(source=r["source_norm"], source_ast=r["source_ast"], teachers=r["teacher_keys"])
        for r in records
    }


def registration():
    sources = [
        Path(__file__).resolve(),
        *(
            ROOT / "scripts" / f
            for f in (
                "v37_embargo.py",
                "v37_cpu.py",
                "v37_audit_native.py",
                "v37_timeout.py",
                "v37_next_native.py",
                "frontier_search.py",
                "frontier_meter.py",
                "instrumentation/SatCounter.java",
                "audit_pivot32.py",
                "fullmenu406_verify.py",
                "escape_full_root.py",
                "escape_families/EscapeTerms.java",
                "escape_families/stress.py",
                "full_menu_screen.py",
            )
        ),
        *(
            ROOT / "rl/equality_explorer" / f
            for f in (
                "proposals.py",
                "exclusion_mutation.py",
                "exclusion_oracle.py",
                "mutation_membership.py",
                "score_exclusion.py",
                "transfer_check.py",
                "TransferCheck.java",
            )
        ),
    ]
    return dict(
        acgn=cpu.COMMIT,
        pipeline=native.PIPELINE,
        seed=cpu.SEED,
        model=None,
        adapter_sha256=None,
        dataset=payload_hash(embargo.DATA),
        split_gate=file_hash(embargo.OUT / "SHA256SUMS"),
        training_references=file_hash(REFERENCE),
        rows=3708,
        inputs=3568,
        shards=SHARDS,
        assignment="Lexically sorted contextual input keys, round-robin across shards.",
        screen="Frozen symbolic-multi with 32 slots, including exhaustion. Only zero-hit inputs then receive "
        "all still eligible uncapped one-step spellings, including aliases of seen keys.",
        timeout="60 s strict workers and v37_timeout on every path. Stop on unresolved evidence.",
        replay="New workers, exact spellings and original declarations. CanDis v45, Rewarder, SAT4J 3/3, 4/4, "
        "5/4, then 8/3, 8/4, 16/4 on either resolved endpoint containing #. Pool vetoes by input and key.",
        curriculum="Dead has no surviving pair. Multihop has a surviving pivot descendant outside the entire "
        "normalized uncapped root menu with a surviving ancestor chain. Other solved inputs are easy. "
        "A capped hit that vanishes in stress triggers a complete residual root check before routing.",
        costs="Per-shard cumulative wall time and SAT4J entries include menu normalization, CPU search and fresh "
        "adjudication. Coordinator wall time is recorded separately. Zero GPU usage.",
        source_sha256={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
    )


def prepare_menu(r, norm, strict):
    raw = cpu.proposal_candidates(r["source"], limit=sys.maxsize)
    filtered = cpu.mutation_menu(r["context"], r["source"])
    require(len(set(raw)) == len(raw) and set(filtered) <= set(raw), "Changed menu")
    keys, unresolved = normalize_menu(
        raw,
        r["context"],
        norm.normalize,
        lambda text: checked_with_counterexample(strict, r, text, cpu.SEMANTIC),
    )
    return dict(
        input_key=r["input_key"],
        id=r["id"],
        uniform32=filtered,
        raw=raw,
        keys=keys,
        unresolved_menu=[s for s in filtered if s in unresolved],
        raw_unresolved=unresolved,
    )


def remaining(r, menu, draws):
    """Use the registered v37_cpu inventory, preserving every eligible unseen spelling."""
    key = r["input_key"]
    checked = [d for d in draws if d["candidate"] in menu["keys"]]
    screen = SimpleNamespace(
        residual=[r], references=references([r]), menus={key: menu}, prefix={key: checked}
    )
    [inv] = cpu.inventory(screen)
    return [a for a in inv["options"] if a["selection"] in cpu.TEST]


def supplemental(r, ref, option, work):
    """The v37_cpu full-root rule and its native witnesses, with the timeout guard."""
    norm, strict, wider = work
    text = option["candidate"]
    parsed = norm.normalize(r["context"], text)
    v = checked_with_counterexample(strict, r, text, cpu.SEMANTIC)
    require(
        option["normalized_candidate"] == parsed["normalized_sha256"]
        and not parsed.get("unresolved_obligations")
        and v["status"] not in INFRA | {"ERROR"}
        and v.get("candidate_ast_sha256") == parsed["ast_sha256"]
        and v["source_ast_sha256"] == ref["source_ast"],
        f"Bad supplemental verdict {r['id']}: {v}",
    )
    item = dict(input_key=r["input_key"], **option, scope3=v, scopes4_5=None, unresolved=[])
    if eligible_at_three(item, ref):
        item["scopes4_5"] = wider.check({**r, "candidate": text})["checks"]
    item["decision"] = decision(item, ref)
    require(item["decision"] != "unresolved", f"Unresolved root {r['id']}")
    return item


def positives(row):
    for d in row["draws"]:
        if d["discovery"]:
            yield d, d["stage"], d["ordinal"], d["verification"]
    for d in row["supplement"]:
        if d["decision"] == "verified":
            yield d, "uncapped-root", None, d["scope3"]


def claims(records):
    surfaces = {}
    for row in records:
        key = row["input_key"]
        for d, stage, slot, _ in positives(row):
            surface = key, d["candidate"]
            require(surface not in surfaces, "Duplicate positive spelling")
            surfaces[surface] = dict(
                key=d["normalized_candidate"], claims={stage: [dict(status="verified", slot=slot)]}
            )
    return surfaces


def adjudicate(folder, inputs, records, *, run):
    refs = references(inputs.values())
    surfaces = claims(records)
    if run:
        folder.mkdir()
        with patch.object(native, "checked_native", checked_with_counterexample):
            native.check_native(folder, inputs, refs, surfaces)
    checked, borderline = check_proof(folder, inputs, refs, surfaces)
    require(not borderline, "Unresolved possible hit")
    identities = ("source_ast_sha256", "candidate_ast_sha256", "source_canonical", "candidate_canonical")
    expected = {
        (row["input_key"], d["candidate"]): [v[k] for k in identities]
        for row in records
        for d, _, _, v in positives(row)
    }
    for p in rows(folder / "bounded.jsonl.gz"):
        v = p["scope3"]
        require(
            v["pipeline"] == native.PIPELINE
            and [v[k] for k in identities] == expected[p["input_key"], p["candidate"]],
            "Replay identity mismatch",
        )
    require(all(c["outcome"] != "inconclusive" for c in checked.values()), "Unresolved stress checks")
    return checked


@contextmanager
def trace_failures(incidents):
    """Also retain transient failures followed by a normal retry."""
    score = native.Verifier.score
    transfer = native.transfer_check.Worker.one

    def traced(self, context, source, text):
        result = score(self, context, source, text)
        if result["status"] in ("TIMEOUT", "WORKER_ERROR"):
            incidents.append(
                dict(kind="strict", context=context, source=source, candidate=text, attempt=result)
            )
        return result

    def wider(self, request):
        result = transfer(self, request)
        if result["status"] in ("TIMEOUT", "ERROR"):
            incidents.append(dict(kind="transfer", request=request, attempt=result))
        return result

    with patch.object(native.Verifier, "score", traced), patch.object(
        native.transfer_check.Worker, "one", wider
    ):
        yield


def run_shard(folder, batch, pin):
    if folder.is_dir():
        # No partial files can enter a resumed run, including unlisted additions.
        validate(folder)
        listed = {line.split("  ", 1)[1] for line in (folder / "SHA256SUMS").read_text().splitlines()}
        actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
        require(actual == listed | {"SHA256SUMS"}, "Interrupted or extra shard output")
        require(
            read(folder / "receipt.json") == dict(design=pin, keys=[r["input_key"] for r in batch]),
            "Different registration or shard",
        )
        return read(folder / "cost.json")
    # Never write incomplete shards to the study. Failed attempts remain in
    # independent scratch directories, and only sealed shards can be resumed.
    scratch = Path(tempfile.mkdtemp(prefix="hard-screen-" + folder.name + "-", dir=cpu.BUILD))
    try:
        cost = compute_shard(scratch, batch, pin)
        shutil.move(str(scratch), str(folder))
        return cost
    except BaseException:
        print(f"Stopped shard {folder.name}, incomplete attempt at {scratch}", file=sys.stderr, flush=True)
        raise


def compute_shard(folder, batch, pin):
    start = time.monotonic()
    inputs = indexed(batch, "input_key")
    refs = references(batch)
    frontier = guard_frontier(cpu.frontier_type())
    incidents, curves, recorded = [], [], []
    write(folder / "receipt.json", dict(design=pin, keys=list(inputs)))
    with tempfile.TemporaryDirectory() as tmp, meter(tmp, cpu.RELEASE) as snapshot, trace_failures(incidents):
        # javac's main class is named jdk.compiler/com.sun.tools.javac.Main.
        Path(tmp, "observations/jdk.compiler").mkdir()

        def tick(stage):
            curves.append(
                dict(
                    stage=stage,
                    inputs=len(recorded),
                    wall_s=time.monotonic() - start,
                    cuda_stream_s=0,
                    **snapshot(),
                )
            )

        with native.workers() as workers:
            norm, strict, wider = workers
            for r in batch:
                key = r["input_key"]
                menu = prepare_menu(r, norm, strict)
                state = frontier(r, menu, refs[key], strict, norm, wider, True)
                ds = [state.step(slot) for slot in range(1, BUDGET + 1)]
                require(not any(d["possible_discovery"] for d in ds), f"Unresolved capped hit {key}")
                rest = [] if any(d["discovery"] for d in ds) else remaining(r, menu, ds)
                sup = [supplemental(r, refs[key], item, workers) for item in rest]
                recorded.append(dict(input_key=key, menu=menu, draws=ds, supplement=sup))
                tick("screen")
                if len(recorded) % 20 == 0:
                    print(f"{folder.name} screened {len(recorded)}/{len(batch)}", flush=True)
        checked = adjudicate(folder / "audit", inputs, recorded, run=True)
        tick("audit")
        # This extra pass is only needed if every provisional capped hit was vetoed.
        reserve = reserve_inputs(recorded, checked)
        if reserve:
            supplement = []
            with native.workers() as workers:
                for row in reserve:
                    k = row["input_key"]
                    rest = remaining(inputs[k], row["menu"], row["draws"])
                    additional = [supplemental(inputs[k], refs[k], item, workers) for item in rest]
                    supplement.append(dict(input_key=k, draws=[], supplement=additional))
            adjudicate(folder / "reserve-audit", inputs, supplement, run=True)
            PUBLISH(folder / "reserve.jsonl.gz", supplement)
            tick("post-stress-census")
    PUBLISH(folder / "ledger.jsonl.gz", recorded)
    PUBLISH(folder / "resource-curves.jsonl.gz", curves)
    PUBLISH(folder / "incidents.jsonl.gz", incidents)
    cost = dict(**curves[-1], elapsed_s=time.monotonic() - start, incidents=len(incidents))
    write(folder / "cost.json", cost)
    seal(folder)
    return cost


def outcomes(row, checked):
    key = row["input_key"]
    observed = defaultdict(list)
    for d, _, _, _ in positives(row):
        observed[d["normalized_candidate"]].append(checked[key, d["candidate"]]["outcome"])
    return {n: pool(v) for n, v in observed.items()}


def reserve_inputs(records, checked):
    return [
        r
        for r in records
        if any(d["discovery"] for d in r["draws"]) and not (set(outcomes(r, checked).values()) & PASS)
    ]


def characterize(r, row, checked):
    """Only a complete chain of surviving pivots counts towards the hard multihop stratum."""
    statuses = outcomes(row, checked)
    accepted = {n for n, tag in statuses.items() if tag in PASS}
    hits, chain = {}, {0}
    menu = row["menu"]
    root = set(menu["keys"].values())
    for d, stage, slot, _ in positives(row):
        n = d["normalized_candidate"]
        require(n and n != r["source_norm"] and n not in r["teacher_keys"], "Input/teacher admitted")
        if n not in accepted or n in hits:
            continue
        parent = d.get("parent_slot", 0)
        if slot is not None and parent in chain:
            chain.add(slot)
        parent_text = r["source"] if not parent else row["draws"][parent - 1]["candidate"]
        hard = stage == "pivot" and slot in chain and n not in root and not menu["raw_unresolved"]
        hits[n] = dict(
            input_key=r["input_key"],
            id=r["id"],
            origin=r["origin"],
            normalized_candidate=n,
            candidate=d["candidate"],
            stage=stage,
            ordinal=slot,
            depth=d.get("parent_depth", 0) + 1,
            parent_candidate=parent_text,
            parent_slot=parent,
            multihop=hard,
            pooled_stress=statuses[n],
        )
    multi = sum(p["multihop"] for p in hits.values())
    status = "multihop" if multi else "easy" if hits else "dead"
    return (
        dict(**r, status=status, cpu_pairs=len(hits), multihop_pairs=multi, candidate_keys=sorted(hits)),
        list(hits.values()),
        Counter(statuses.values()),
    )


def warm_history(r, row):
    """Rehydrate the negative cache only after the complete frontier has failed."""
    prefix = []
    for d in row["draws"]:
        item = {f: d.get(f) for f in WARM_FIELDS}
        if item["discovery"]:
            # The original unmodified attempt is retained in the shard ledger.
            item.update(discovery=False, exclude_body=False, reason="stress_veto")
        if item["stage"] == "pivot":
            # A failed parent is not a viable frontier. Preserve the negative
            # spelling and its ordinal in the initial cache, without a parent.
            item.update(stage="root", screen_stage="pivot")
        prefix.append(item)
    ref = references([r])[r["input_key"]]
    for test in row["supplement"]:
        ordinal = len(prefix) + 1
        if test["decision"] == "verified":
            prefix.append(
                dict(
                    id=r["id"],
                    input_key=r["input_key"],
                    ordinal=ordinal,
                    stage="uncapped-root",
                    typed=True,
                    normalized_candidate=test["normalized_candidate"],
                    status=test["scope3"]["status"],
                    candidate=test["candidate"],
                    reason="stress_veto",
                    discovery=False,
                    possible_discovery=False,
                    exclude_body=False,
                )
            )
        else:
            prefix.append(rejected_draw(test, ordinal, r, ref))
    return dict(input_key=r["input_key"], events=prefix)


def verify_search(row, r):
    key, menu = row["input_key"], row["menu"]
    require(
        menu["input_key"] == key == r["input_key"]
        and menu["id"] == r["id"]
        and len(row["draws"]) == BUDGET
        and set(menu["keys"]) == set(menu["raw"])
        and menu["raw"] == cpu.proposal_candidates(r["source"], limit=sys.maxsize)
        and menu["uniform32"] == cpu.mutation_menu(r["context"], r["source"]),
        "Root menu drift",
    )
    rebased = set()
    for i, d in enumerate(row["draws"], 1):
        require(
            d["ordinal"] == i
            and d["input_key"] == key
            and d["id"] == r["id"]
            and not d["possible_discovery"],
            "CPU slot drift",
        )
        if d["discovery"]:
            proof = dict(
                scope3=d["verification"],
                scopes4_5=d["scopes4_5"],
                normalized_candidate=d["normalized_candidate"],
                unresolved=d.get("unresolved_normalization", []),
            )
            require(decision(proof, references([r])[key]) == "verified", "Capped hit lost strict evidence")
        if d["stage"] == "exhausted":
            require(d["candidate"] is None and not d["discovery"], "Spurious exhausted draw")
            continue
        n = d["normalized_candidate"]
        identity = ("typed", n) if n else ("untyped", d["candidate"].strip())
        require(identity not in rebased, "Repeated capped key")
        rebased.add(identity)
        if d["stage"] == "root":
            require(
                d["candidate"] in menu["uniform32"]
                and menu["keys"][d["candidate"]] == n
                and d["parent_slot"] == 0
                and d["parent_key"] == r["source_norm"],
                "Wrong root draw",
            )
        else:
            p = d["parent_slot"]
            require(
                d["stage"] == "pivot"
                and 0 < p < i
                and row["draws"][p - 1]["discovery"]
                and d["parent_key"] == row["draws"][p - 1]["normalized_candidate"],
                "Invalid pivot parent",
            )
    if any(d["discovery"] for d in row["draws"]):
        require(not row["supplement"], "Unnecessary full-root stage")
    else:
        verify_supplement(r, row, row["supplement"])


def verify_supplement(r, row, supp):
    ref = references([r])[r["input_key"]]
    for expected, actual in zip(remaining(r, row["menu"], row["draws"]), supp, strict=True):
        require(
            all(actual[f] == v for f, v in expected.items())
            and actual["input_key"] == r["input_key"]
            and actual["scope3"]["source_ast_sha256"] == ref["source_ast"]
            and decision(actual, ref) == actual["decision"] in {"verified", "rejected"},
            "Incomplete root census",
        )


def shard_inputs(inputs):
    keys = sorted(inputs)
    return [[inputs[k] for k in keys[i::SHARDS]] for i in range(SHARDS)]


def read_shard(folder, batch, pin):
    validate(folder)
    inputs = indexed(batch, "input_key")
    require(read(folder / "receipt.json") == dict(design=pin, keys=list(inputs)), "Shard moved")
    records = list(rows(folder / "ledger.jsonl.gz"))
    require([r["input_key"] for r in records] == list(inputs), "Incomplete shard")
    for row in records:
        verify_search(row, inputs[row["input_key"]])
    checked = adjudicate(folder / "audit", inputs, records, run=False)
    reserve = reserve_inputs(records, checked)
    if reserve:
        more = list(rows(folder / "reserve.jsonl.gz"))
        checked.update(adjudicate(folder / "reserve-audit", inputs, more, run=False))
        for row, extra in zip(reserve, more, strict=True):
            require(row["input_key"] == extra["input_key"] and not extra["draws"], "Wrong reserve")
            verify_supplement(inputs[row["input_key"]], row, extra["supplement"])
            row["supplement"] = extra["supplement"]
    else:
        require(not (folder / "reserve.jsonl.gz").exists(), "Unneeded reserve")
    return records, checked


def reduce_screen(out, inputs, *, publish):
    pin = file_hash(out / "design.json")
    curriculum, menus, prefixes, pairs = [], [], [], []
    costs, counts, verdicts = [], Counter(), Counter()
    for i, batch in enumerate(shard_inputs(inputs)):
        folder = out / "shards" / f"{i:02d}"
        records, checked = read_shard(folder, batch, pin)
        cost = read(folder / "cost.json")
        curve = list(rows(folder / "resource-curves.jsonl.gz"))
        require(
            curve[-1]["sat_calls"] == cost["sat_calls"] > 0
            and cost["inputs"] == len(batch)
            and all(b[k] >= a[k] for a, b in zip(curve, curve[1:]) for k in ("wall_s", "sat_calls"))
            and cost["incidents"] == sum(1 for _ in rows(folder / "incidents.jsonl.gz")),
            "Cost drift",
        )
        costs.append(dict(shard=i, **cost))
        for row in records:
            r = inputs[row["input_key"]]
            item, hits, outcomes_by_key = characterize(r, row, checked)
            curriculum.append(item)
            menus.append(row["menu"])
            pairs.extend(hits)
            verdicts.update(outcomes_by_key)
            counts["supplemental_spellings"] += len(row["supplement"])
            if item["status"] == "dead":
                prefixes.append(warm_history(r, row))
            counts["rescanned_after_stress"] += int(
                any(d["discovery"] for d in row["draws"])
                and not any(p["stage"] != "uncapped-root" for p in hits)
            )
    require(
        len(curriculum) == len(inputs)
        and len(pairs) == len({(p["input_key"], p["normalized_candidate"]) for p in pairs}),
        "Duplicate normalized pair",
    )
    for name, items in (("menus", menus), ("curriculum", curriculum), ("prefix", prefixes), ("pairs", pairs)):
        path = out / (name + ".jsonl.gz")
        items.sort(key=lambda r: (r["input_key"], r.get("normalized_candidate", "")))
        if publish:
            PUBLISH(path, items)
        else:
            require(all(a == b for a, b in zip(items, rows(path), strict=True)), f"{name} mismatch")
    summary = dict(
        train_rows=sum(len(r["members"]) for r in curriculum),
        inputs=len(curriculum),
        slots=BUDGET * len(curriculum),
        status={
            part: dict(Counter(r["status"] for r in curriculum if part in ("all", r["origin"])))
            for part in ("all", "alloy4fun", "synthetic")
        },
        pairs=len(pairs),
        hard_descendants=sum(p["multihop"] for p in pairs),
        outcomes=dict(verdicts),
        sat_calls=sum(c["sat_calls"] for c in costs),
        cuda_stream_s=0,
        incidents=sum(c["incidents"] for c in costs),
        worker_wall_s=sum(c["elapsed_s"] for c in costs),
        **counts,
    )
    if publish:
        write(out / "summary.json", summary)
        write(out / "resource-curves.json", costs)
    else:
        require(
            read(out / "summary.json") == summary and read(out / "resource-curves.json") == costs,
            "Totals drift",
        )
    return summary


def load_curriculum(root=OUT):
    """Check the family embargo and evidence before exposing any training examples."""
    inputs = training_rows()
    validate(root)
    require(read(root / "design.json") == registration(), "Unregistered curriculum")
    data = list(rows(root / "curriculum.jsonl.gz"))
    require([r["input_key"] for r in data] == sorted(inputs), "Incomplete curriculum")
    for row in data:
        require(all(row[f] == v for f, v in inputs[row["input_key"]].items()), "Changed curriculum source")
        keys = set(row["candidate_keys"])
        require(
            len(keys) == row["cpu_pairs"] == len(row["candidate_keys"])
            and 0 <= row["multihop_pairs"] <= len(keys)
            and row["status"] == ("multihop" if row["multihop_pairs"] else "easy" if keys else "dead")
            and not keys.intersection([row["source_norm"], *row["teacher_keys"]]),
            "Invalid CPU partition",
        )
    return data


def dead_handoff(draws=5192, root=OUT):
    """Inputs, exclusion histories and menus for residual_search.handoff in training-only exploration."""
    data = load_curriculum(root)
    dead = [r for r in data if r["status"] == "dead"]
    keys = {r["input_key"] for r in dead}
    prefix = {r["input_key"]: r["events"] for r in rows(root / "prefix.jsonl.gz")}
    menus = {r["input_key"]: r for r in rows(root / "menus.jsonl.gz") if r["input_key"] in keys}
    require(set(prefix) == set(menus) == keys, "Incomplete CPU-dead handoff")
    return Screen(
        protocol=read(root / "design.json"),
        summary=read(root / "summary.json"),
        residual=dead,
        prefix=prefix,
        budgets=allocate(sorted(keys), draws),
        menus=menus,
        references=references(dead),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native", action="store_true", help="Run fresh CPU workers or resume completed shards"
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    inputs = training_rows()
    out = args.out.resolve()
    design = registration()
    if args.native:
        require(0 < args.jobs <= SHARDS, "Invalid parallelism")
        require(not (out / "SHA256SUMS").exists(), "Study already sealed")
        (out / "shards").mkdir(parents=True, exist_ok=True)
        cpu.verify_build(cpu.CLASSES, cpu.NORMALIZER, cpu.RELEASE)
        if (out / "design.json").exists():
            require(read(out / "design.json") == design, "Source, cohort or registration changed")
        else:
            write(out / "design.json", design)
        pin = file_hash(out / "design.json")
        reused = sorted(p.name for p in (out / "shards").iterdir() if (p / "SHA256SUMS").is_file())
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [
                executor.submit(run_shard, out / "shards" / f"{i:02d}", batch, pin)
                for i, batch in enumerate(shard_inputs(inputs))
            ]
            try:
                for n, job in enumerate(as_completed(futures), 1):
                    print(f"Finished shard {n}/{len(futures)}", job.result(), flush=True)
            except BaseException:
                for task in futures:
                    task.cancel()
                raise
        write(
            out / "timing.json",
            dict(
                jobs=args.jobs,
                coordinator_wall_s=time.monotonic() - start,
                cuda_stream_s=0,
                reused_shards=reused,
            ),
        )
        result = reduce_screen(out, inputs, publish=True)
        (out / "README.md").write_text(
            """# Training-only CPU screen

The split gate runs before reading the normalized training references. Identical
sources with identical declarations share an input key and keep every teacher.
The initial 32 slots use the frozen symbolic frontier. Remaining eligible raw
root spellings are checked for every unsolved input. New workers recheck every
submitted positive against its original endpoints. See design.json for bounds.

The curriculum partitions sources into dead, multihop and easy. A multihop
input has a verified chain to a descendant absent from the full one-step menu.
A dead input has no surviving rewrite. The raw two-stage attempts are preserved
in each shard, separate from the negative cache in prefix.jsonl.gz. A pivot
whose parent failed stress has no active parent in that cache. Its screen_stage
retains the original provenance. The screen uses no adapter or GPU.

Every shard contains a resource curve including independent verification.
The top-level curve file records shard totals. timing.json is coordinator
elapsed time for the last invocation. Concurrent shard times overlap.

Run `PYTHONPATH=.:scripts python scripts/v37_hard_screen.py` to recount or add
`--native --out build/fresh-hard-screen --jobs 4` to reproduce in a fresh directory.
"""
        )
        seal(out)
    else:
        validate(out)
        require(read(out / "design.json") == design, "Changed CPU screen design")
        result = reduce_screen(out, inputs, publish=False)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
