#!/usr/bin/env python3
"""Charge eight frozen v3.6 direct proposals and compare pivot versus root mutation at 32 draws."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import random
import tempfile

from replicate import CLASSES, NORMALIZER, RELEASE, ROOT, SEED, SEMANTIC, digest, jsonl, prepare, read
from rl.equality_explorer import transfer_check
from rl.equality_explorer.exclusion_mutation import mutation_menu, write_json
from rl.equality_explorer.exclusion_oracle import ExclusionOracle
from rl.equality_explorer.mutation_membership import normalize_menu, proven_outside, root_support
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import build_references, checked_native
from rl.equality_explorer.train import stable_seed
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

ARMS = ("uniform", "always_root", "hybrid")
MATCHED = ROOT / "evidence/v3.6/matched-706"
BUDGET = 32
PREFIX = 8


def read_input_rows(path, expected):
    raw = gzip.decompress(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Frozen input ledger digest mismatch: {path}")
    return [json.loads(line) for line in raw.splitlines()]


def select_mutation(key, slot, source, root, found, pivots, cursor, pool):
    """Select among currently available surfaces, with independent randomness for each parent and slot."""
    for offset in range(len(pivots)):
        pos = (cursor + offset) % len(pivots)
        parent = pivots[pos]
        options, keys = pool(parent)
        available = [s for s in options if keys[s] not in found]
        if available:
            cursor = (pos + 1) % len(pivots)
            stage = "pivot"
            break
    else:
        parent = source
        keys = root["keys"]
        available = [s for s in root["uniform32"] if keys[s] not in found]
        stage = "root" if available else "empty_identity"
    stream = stable_seed(SEED, "pivot-search32-v1", key, slot, parent[0])
    if available:
        candidate = random.Random(stream).choice(available)
        expected = keys[candidate]
    else:
        candidate = source[1]
        expected = source[0]
    return stage, parent, candidate, expected, stream, len(available), cursor


def search_input(row, root, group, reference, normalizer, verifier, worker):
    key = row["input_key"]
    source = (reference["source"], row["source"], 0)
    support = root_support(root)
    menus = {}

    @lru_cache(maxsize=None)
    def native(candidate):
        return checked_native(verifier, row, candidate, SEMANTIC)

    @lru_cache(maxsize=None)
    def transfer(candidate):
        request = {**row, "candidate": candidate}
        checks = worker.check(request)["checks"]
        if any(c["status"] in {"TIMEOUT", "ERROR"} for c in checks):
            checks = worker.check(request)["checks"]
        return checks

    def pivot_pool(parent):
        normalized, candidate, ordinal = parent
        if normalized not in menus:
            surfaces = mutation_menu(row["context"], candidate)
            keys, unresolved = normalize_menu(surfaces, row["context"], normalizer.normalize, native)
            menus[normalized] = dict(id=row["id"], input_key=key, parent_key=normalized,
                                     parent_candidate=candidate, parent_slot=ordinal, options=surfaces,
                                     keys=keys, unresolved_menu=unresolved)
        menu = menus[normalized]
        return menu["options"], menu["keys"]

    branches = {}
    for arm in ARMS:
        oracle = ExclusionOracle([row], {key: reference}, lambda _, c: native(c),
                                 normalizer.normalize, lambda _, c: transfer(c), budget=BUDGET)
        found = oracle.histories[key].found
        pivots = []
        cursor = 0
        draws = []
        for slot in range(1, BUDGET + 1):
            if arm != "uniform" and slot <= PREFIX:
                stage, parent, eligible = "model", source, None
                stream = group["seed"]
                candidate = group["candidates"][slot - 1]
            else:
                stage, parent, candidate, expected, stream, eligible, cursor = select_mutation(
                    key, slot, source, root, found, pivots, cursor, pivot_pool)
            result = oracle.score(dict(id=row["id"], input_key=key, ordinal=slot, seed=stream,
                                       candidate=candidate))
            dest = result["normalized_candidate"]
            outside = proven_outside(dest, support)
            if stage != "model" and (dest != expected or (result["exclude_body"] and not result["discovery"])):
                raise ValueError(f"Menu or exclusion mismatch: {row['id']} {arm} {slot}")
            if arm == "hybrid" and stage == "model" and result["discovery"] and outside:
                pivots.append((dest, candidate, slot))
            result.update(arm=arm, stage=stage, parent_key=parent[0], parent_slot=parent[2],
                          eligible_before_draw=eligible, outside_root_menu=outside)
            draws.append(result)
        branches[arm] = draws
    return {"arms": branches, "pivot_menus": list(menus.values())}


def aggregate(folder, schedule, menus, expected_prefix):
    sets = {arm: set() for arm in ARMS}
    unresolved = {arm: set() for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    stages = {arm: {s: Counter() for s in ("model", "root", "pivot", "empty_identity")} for arm in ARMS}
    full_cohort = set()
    hits = {arm: set() for arm in ARMS}
    with ExitStack() as stack:
        ledgers = {}
        for arm in ARMS:
            (folder / arm).mkdir(exist_ok=True)
            ledgers[arm] = stack.enter_context((folder / arm / "draws.partial").open("w"))
        pivot_file = stack.enter_context((folder / "pivot-menus.partial").open("w"))
        for record in schedule:
            key = record["input_key"]
            input_results = read(folder / "per-input" / (key + ".json"))
            if all(all(d["stage"] != "empty_identity" for d in draws)
                   for draws in input_results["arms"].values()):
                full_cohort.add(key)
            for pivot in input_results["pivot_menus"]:
                print(json.dumps(pivot, allow_nan=False), file=pivot_file)
            for arm, draws in input_results["arms"].items():
                if len(draws) != BUDGET:
                    raise ValueError("Incomplete arm")
                for idx, d in enumerate(draws, 1):
                    if (d["arm"], d["id"], d["input_key"], d["ordinal"]) != (arm, record["id"], key, idx):
                        raise ValueError("Scored draw order mismatch")
                    if d["stage"] == "model":
                        old = expected_prefix[(key, idx)]
                        if not (d["candidate"] == old["candidate"]
                                and d["discovery"] == old["discovery"]
                                and d["typed"] == old["verification"]["typed"]
                                and d["normalized_candidate"] == old["normalized_candidate"]):
                            raise ValueError(f"Direct prefix diverged at {key} {idx}")
                    print(json.dumps(d, allow_nan=False), file=ledgers[arm])
                    pair = key, d["normalized_candidate"]
                    if d["discovery"]:
                        if pair in sets[arm]:
                            raise ValueError("Duplicate credited discovery")
                        sets[arm].add(pair)
                        hits[arm].add(key)
                    if d["possible_discovery"]:
                        unresolved[arm].add(pair)
                    for totals in (counts[arm], stages[arm][d["stage"]]):
                        totals.update(draws=1, discoveries=int(d["discovery"]), typed=int(d["typed"]),
                                      typed_repeats=int(d["typed"] and not d["first_output"]))
    for arm in ARMS:
        (folder / arm / "draws.partial").replace(folder / arm / "draws.jsonl")
    (folder / "pivot-menus.partial").replace(folder / "pivot-menus.jsonl")
    result = {}
    for arm in ARMS:
        c = counts[arm]
        result[arm] = dict(c, discovery_inputs=len(hits[arm]), hit_at_32=len(hits[arm]) / len(schedule),
                           typed_repeat_rate=c["typed_repeats"]/c["typed"],
                           unresolved_additional_pairs=len(unresolved[arm]-sets[arm]), by_stage=stages[arm],
                           draws_sha256=digest(folder / arm / "draws.jsonl"),
                           common_full_draw_inputs=len(full_cohort),
                           common_full_draw_discoveries=sum(k in full_cohort for k, _ in sets[arm]),
                           common_full_draw_hits=len(hits[arm] & full_cohort))
    return dict(complete=True, inputs=len(menus), draws_per_arm=len(schedule)*BUDGET,
                protocol_sha256=digest(folder/"protocol.json"), references_sha256=digest(folder/"references.json"),
                pivot_menus_sha256=digest(folder/"pivot-menus.jsonl"), arms=result)


def run(args):
    prepare(args.work)
    verify_build(CLASSES, NORMALIZER, RELEASE)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    schedule_file = args.work/"schedules/heldout.jsonl"
    data = args.work/"cohort/dataset/examples.jsonl"
    schedule = list(jsonl(schedule_file))
    menu_build = read(args.menus.with_suffix(".build.json"))
    gen = read(MATCHED/"generated/direct/report.json")
    scored = read(MATCHED/"scored/direct/summary.json")
    if not (len(schedule) == 649 and gen["complete"] and scored["complete"] and menu_build["complete"]
            and gen["parent_adapter_sha256"] == read(MATCHED/"training/direct/report.json")["adapter_sha256"]
            and read(ROOT/"deps/acgn.json")["commit"] == scored["acgn_commit"]
            and digest(args.menus) == menu_build["menu_sha256"]
            and digest(schedule_file) == menu_build["schedule_sha256"]
            and digest(data) == scored["data_sha256"]
            and digest(NORMALIZER/"build.json") == scored["normalizer_sha256"] == menu_build["normalizer_sha256"]
            and digest(CLASSES.parent/"build.json") == scored["verifier_build_sha256"]):
        raise ValueError("Frozen cohort, model or menu provenance mismatch")
    menus = list(jsonl(args.menus))
    groups = read_input_rows(MATCHED/"generated/direct/candidates.jsonl.gz", gen["ledger_sha256"])
    draws = read_input_rows(MATCHED/"scored/direct/draws.jsonl.gz", scored["draws_sha256"])
    expected = {(d["input_key"], d["ordinal"]): d for d in draws}
    if len(expected) != len(draws) or len(draws) != len(schedule)*PREFIX:
        raise ValueError("Incomplete direct prefix")
    protocol = dict(inputs=len(schedule), seed=SEED, budget=BUDGET, model_prefix=PREFIX,
                    acgn_commit=scored["acgn_commit"], source_sha256=digest(Path(__file__)),
                    adapter_sha256=gen["parent_adapter_sha256"], schedule_sha256=digest(schedule_file),
                    menu_sha256=digest(args.menus), dataset_sha256=digest(data),
                    verifier_build_sha256=scored["verifier_build_sha256"],
                    normalizer_build_sha256=scored["normalizer_sha256"], generated_sha256=gen["ledger_sha256"],
                    previous_model_draws_sha256=scored["draws_sha256"],
                    mutation_stream="stable_seed(seed, 'pivot-search32-v1', input_key, slot, normalized_parent)",
                    empty_menu="Submit original predicate as a charged identity fallback")
    with ExitStack() as stack:
        lock = stack.enter_context((folder/"writer.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder/"protocol.json").exists() and read(folder/"protocol.json") != protocol:
            raise ValueError("Output directory belongs to another protocol")
        write_json(folder/"protocol.json", protocol)
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        worker = transfer_check.Worker(transfer_check.build(temp, RELEASE), 60)
        stack.callback(worker.close)
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        verifier = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        refs = build_references(schedule, data, norm)
        write_json(folder/"references.json", refs)
        (folder/"per-input").mkdir(exist_ok=True)
        for i, (row, root, group) in enumerate(zip(schedule, menus, groups, strict=True), 1):
            ident = (row["id"], row["input_key"])
            if any((r["id"], r["input_key"]) != ident for r in (root, group)) or group["seed"] != row["sampling_seed"]:
                raise ValueError("Menu or model group has wrong source")
            if len(group["candidates"]) != PREFIX:
                raise ValueError("Model sample count changed")
            path = folder/"per-input"/(row["input_key"] + ".json")
            if not path.exists():
                result = search_input(row, root, group, refs[row["input_key"]], norm, verifier, worker)
                tmp = path.with_suffix(".partial")
                tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
                tmp.replace(path)
            if i % 50 == 0:
                print(f"{i}/{len(schedule)} inputs", flush=True)
        comparison = aggregate(folder, schedule, menus, expected)
        write_json(folder/"comparison.json", comparison)
        print(json.dumps(comparison, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Prepared cohort directory")
    parser.add_argument("--menus", type=Path, required=True, help="Full v3.6 menus from prepare_mutation_menus")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
