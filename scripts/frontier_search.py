#!/usr/bin/env python3
"""Run frozen v3.6 search with per-input distinct-key sampling, verified parents, and measured costs."""
import time
CLI_STARTED = time.monotonic()

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import random
import tempfile

from replicate import CLASSES, NORMALIZER, RELEASE, ROOT, SEED, SEMANTIC, digest, jsonl, prepare, read
from frontier_meter import FIELDS, SOURCE as METER_SOURCE, meter
from pivot_search32 import read_input_rows
from rl.equality_explorer import transfer_check
from rl.equality_explorer.exclusion_mutation import mutation_menu, write_json
from rl.equality_explorer.exclusion_oracle import ExclusionOracle
from rl.equality_explorer.mutation_membership import normalize_menu, proven_outside, root_support
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.train import stable_seed
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

BASE = ROOT / "evidence/v3.6/pivot-search-32"
BUDGET = 32
CHECKPOINTS = (1, 4, 8, 16, 32)
DEFAULT_MODEL_SLOTS = (1, 2, 9, 10, 17, 18, 25, 26)
SYMBOLIC = ("symbolic-single", "symbolic-multi")


def proposal_key(candidate, normalized):
    # Untyped expressions have no normalized key. Keep each distinct stripped spelling eligible once.
    return ("untyped", candidate.strip()) if normalized is None else ("typed", normalized)


class Frontier:
    def __init__(self, row, frozen_menu, reference, verify, norm, larger, expand):
        self.row = row
        self.key = row["input_key"]
        self.source = dict(key=reference["source"], candidate=row["source"], slot=0, depth=0, stage="root")
        self.frozen_menu = frozen_menu
        self.support = root_support(frozen_menu)
        self.norm = norm
        self.native = lru_cache(None)(lambda text: checked_native(verify, row, text, SEMANTIC))
        self.expand = expand
        self.history = []
        self.parents = [self.source]
        self.unbuilt = [self.source]
        self.pool = {}
        self.seen = set()

        def transfer(_, text):
            request = {**row, "candidate": text}
            checks = larger.check(request)["checks"]
            if any(c["status"] in {"ERROR", "TIMEOUT"} for c in checks):
                checks = larger.check(request)["checks"]
            return checks

        self.oracle = ExclusionOracle([row], {self.key: reference}, lambda _, text: self.native(text),
                                      norm.normalize, transfer, budget=BUDGET)

    def build_menus(self):
        for parent in self.unbuilt:
            options = mutation_menu(self.row["context"], parent["candidate"])
            keys, unresolved = normalize_menu(options, self.row["context"], self.norm.normalize, self.native)
            if parent["slot"] == 0 and (options != self.frozen_menu["uniform32"] or
                    any(self.frozen_menu["keys"][s] != keys[s] for s in options) or
                    set(unresolved) != set(self.frozen_menu["unresolved_menu"])):
                raise ValueError(f"Changed root menu for {self.key}")
            for candidate in options:
                identity = proposal_key(candidate, keys[candidate])
                if identity not in self.seen:
                    # Uniform over distinct keys. First encountered representative/parent wins ties.
                    self.pool.setdefault(identity, (candidate, keys[candidate], parent))
        self.unbuilt.clear()

    def request(self, ordinal, slot):
        parent = self.parents[-1]
        return self.row, list(self.history), parent, ordinal, slot

    def step(self, slot, proposal=None):
        if slot == 1 or proposal is None:
            self.build_menus()
        stage = "model" if proposal is not None else "mutation"
        seed = stable_seed(SEED, "frontier-distinct-v1", self.key, slot)
        parent = self.parents[-1] if proposal is not None else self.source
        eligible = None
        if proposal is not None:
            candidate = proposal["candidate"]
            parent_key = proposal.get("conditioning_parent_key", parent["key"]) or self.source["key"]
            parent = next(p for p in self.parents if p["key"] == parent_key)
            seed = proposal.get("seed", seed)
        elif self.pool:
            eligible = len(self.pool)
            identity = random.Random(seed).choice(sorted(self.pool))
            candidate, expected, parent = self.pool[identity]
            stage = "root" if parent["slot"] == 0 else "pivot"
        else:
            # The slot still counts in @k; no identity placeholder or SAT call is manufactured.
            history = self.oracle.histories[self.key]
            if history.next_ordinal != slot:
                raise ValueError("Budget ledger lost alignment")
            history.next_ordinal += 1
            return dict(id=self.row["id"], input_key=self.key, ordinal=slot, stage="exhausted",
                        eligible_before_draw=0, candidate=None, typed=None, status="EXHAUSTED",
                        reason="exhausted", normalized_candidate=None, discovery=False,
                        possible_discovery=False, first_output=False, promoted=False, seed=seed,
                        parent_slot=None, parent_key=None, parent_depth=None, outside_root_menu=False)
        prior_parents = len(self.parents) - 1
        result = self.oracle.score(dict(id=self.row["id"], input_key=self.key, ordinal=slot,
                                        seed=seed, candidate=candidate))
        normalized = result["normalized_candidate"]
        actual = proposal_key(candidate, normalized)
        if proposal is None and (actual in self.seen or normalized != expected or actual != identity):
            raise ValueError(f"Revisited or changed mutation key at {self.key} #{slot}")
        self.seen.add(actual)
        self.pool.pop(actual, None)
        promote = self.expand and result["discovery"]
        if result["discovery"]:
            discovered = dict(key=normalized, candidate=candidate, slot=slot, depth=parent["depth"] + 1, stage=stage)
            self.history.append(discovered)
            if promote:
                self.parents.append(discovered)
                self.unbuilt.append(discovered)
        result.update(stage=stage, parent_key=parent["key"], parent_slot=parent["slot"],
                      parent_depth=parent["depth"], prior_parents=prior_parents, promoted=promote,
                      eligible_before_draw=eligible, outside_root_menu=proven_outside(normalized, self.support))
        if proposal is not None:
            result["generation"] = {k: v for k, v in proposal.items() if k != "candidate"}
        return result


class Statistics:
    def __init__(self):
        self.at = {k: Counter() for k in CHECKPOINTS}
        self.hits = {k: set() for k in CHECKPOINTS}
        self.reasons = Counter()

    def observe(self, d):
        self.reasons[d["reason"]] += 1
        for k in CHECKPOINTS:
            if d["ordinal"] > k:
                continue
            c = self.at[k]
            c.update(slots=1, evaluated=int(d["stage"] != "exhausted"), exhausted=int(d["stage"] == "exhausted"),
                     discoveries=int(d["discovery"]), typed=int(d["typed"] is True),
                     typed_repeats=int(d["typed"] is True and not d["first_output"]),
                     outside_root=int(d["discovery"] and d["outside_root_menu"]),
                     descendant_discoveries=int(d["discovery"] and bool(d["parent_depth"])),
                     possible=int(d["possible_discovery"]), gpu_s=d["gpu_s"], wall_s=d["wall_s"],
                     **{f: d[f] for f in FIELDS})
            if d["discovery"]:
                self.hits[k].add(d["input_key"])


def run(work, output, arm, *, model=None, limit=None, model_slots=DEFAULT_MODEL_SLOTS,
        model_metadata=None, batch_size=8, invocation_started=None):
    run_started = time.monotonic()
    startup = model_metadata or {}
    setup_gpu_s = startup.get("startup_gpu_s", 0.)
    invocation_started = invocation_started if invocation_started is not None else run_started - startup.get("startup_wall_s", 0.)
    if invocation_started > run_started or not math.isfinite(setup_gpu_s) or setup_gpu_s < 0:
        raise ValueError("Invalid startup measurement")
    if (arm in SYMBOLIC) != (model is None):
        raise ValueError("Specify a callback for each neural arm and none for symbolic arms")
    if batch_size < 1 or (limit is not None and not 1 <= limit <= 649):
        raise ValueError("Invalid batch or cohort size")
    if model is not None and (sorted(set(model_slots)) != list(model_slots) or
                              not all(1 <= slot <= BUDGET for slot in model_slots)):
        raise ValueError("Model ordinals must be strictly ascending within the budget")
    model_slots = tuple(model_slots) if model is not None else ()
    prepare(work)
    verify_build(CLASSES, NORMALIZER, RELEASE)
    base = read(BASE / "search/protocol.json")
    schedule = work / "schedules/heldout.jsonl"
    refs_path = BASE / "search/references.json"
    if not (digest(schedule) == base["schedule_sha256"]
            and digest(CLASSES.parent / "build.json") == base["verifier_build_sha256"]
            and digest(NORMALIZER / "build.json") == base["normalizer_build_sha256"]
            and digest(refs_path) == read(BASE / "search/comparison.json")["references_sha256"]):
        raise ValueError("Verifier, references or cohort differs from the pinned experiment")
    rows = list(jsonl(schedule))
    menus = read_input_rows(BASE / "menus/menus.jsonl.gz", base["menu_sha256"])
    refs = read(refs_path)
    if len(rows) != 649 or len(refs) != len(rows) or any(
            (r["id"], r["input_key"]) != (m["id"], m["input_key"]) for r, m in zip(rows, menus, strict=True)):
        raise ValueError("Incomplete or misaligned frozen schedule")
    rows = rows[:limit]
    output.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), Path(__file__).with_name("frontier_meter.py"),
             METER_SOURCE / "SatCounter.java", METER_SOURCE / "CounterProbe.java"]
    protocol = dict(arm=arm, cohort=len(rows), budget=BUDGET, batch_size=batch_size, acgn=base["acgn_commit"],
                    schedule_sha256=digest(schedule), menu_sha256=base["menu_sha256"], references_sha256=digest(refs_path),
                    verifier_sha256=base["verifier_build_sha256"], normalizer_sha256=base["normalizer_build_sha256"],
                    source_sha256={p.name: digest(p) for p in files}, seed=SEED, model_metadata=model_metadata,
                    model_slots=model_slots,
                    selection="Uniform over distinct keys in union of active menus, first spelling/parent in insertion order; remove every earlier evaluated normalized key (untyped by stripped surface).",
                    promotion="Every discovery at scopes 3,4,5 against original, outside CanDis, source and teachers; single-hop never expands.",
                    sat_calls="Entries to SAT4J Solver.isSatisfiable(IVecInt,boolean) across all search JVMs, including retries, CanDis fallback, Rewarder, and normalization. Trivial translations can require zero backend entries.",
                    alloy_commands="Entries to TranslateAlloyToKodkod.execute_command including trivial solves; rewarder_* are nested subsets.",
                    cost="Online search from cold worker start, generation, root/child menus, verification, normalization and ledger handling; excludes compilation, sealed input loading and output finalization. Each batch generation is charged in full to global elapsed resources on completion and apportioned across its slots for @k totals.")
    write_json(output / "protocol.json", protocol)
    observer = getattr(model, "observe", None)
    stats = Statistics()
    elapsed_gpu = 0.
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        larger = transfer_check.Worker(transfer_check.build(scratch, RELEASE), 60)
        stack.callback(larger.close)
        snapshot = stack.enter_context(meter(scratch, RELEASE))
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        ledger = stack.enter_context(gzip.open(output / "draws.partial.gz", "xt", compresslevel=3))
        started = time.monotonic()
        previous = started
        counters = snapshot()
        for start in range(0, len(rows), batch_size):
            states = [Frontier(r, menus[i], refs[r["input_key"]], strict, norm, larger, arm != "symbolic-single")
                      for i, r in enumerate(rows[start:start + batch_size], start)]
            for slot in range(1, BUDGET + 1):
                proposals = [None] * len(states)
                generation_s = 0.
                if slot in model_slots:
                    requests = [s.request(model_slots.index(slot) + 1, slot) for s in states]
                    before = time.monotonic()
                    if hasattr(model, "generate_many"):
                        proposals = model.generate_many(requests)
                    else:
                        proposals = [model.generate(*r) for r in requests]
                    generation_s = time.monotonic() - before
                    if len(proposals) != len(states) or any(not math.isfinite(p["gpu_s"]) or p["gpu_s"] < 0
                                                            for p in proposals):
                        raise ValueError("Incomplete model batch or invalid CUDA timings")
                    elapsed_gpu += sum(p["gpu_s"] for p in proposals)
                for index, (state, proposal) in enumerate(zip(states, proposals, strict=True)):
                    d = state.step(slot, proposal)
                    if observer is not None:
                        observer(d)
                    now_counts = snapshot()
                    now = time.monotonic()
                    costs = {k: now_counts[k] - counters[k] for k in FIELDS}
                    wall_s = now - previous + generation_s / len(states) - (generation_s if index == 0 else 0.)
                    d.update(arm=arm, model_ordinal=model_slots.index(slot) + 1 if proposal else None,
                             inclusive_cumulative_wall_s=now - invocation_started,
                             inclusive_cumulative_gpu_s=elapsed_gpu + setup_gpu_s, wall_s=wall_s, gpu_s=proposal["gpu_s"] if proposal else 0.,
                             cumulative_wall_s=now - started, cumulative_gpu_s=elapsed_gpu,
                             cumulative_sat_calls=now_counts["sat_calls"], **costs)
                    print(json.dumps(d, allow_nan=False, separators=(",", ":")), file=ledger)
                    stats.observe(d)
                    previous, counters = now, now_counts
            if (start // batch_size) % 4 == 0:
                ledger.flush()
                print(f"{arm}: {start + len(states)}/{len(rows)} inputs", flush=True)
        if counters["alloy_commands"] < 1 or counters["sat_calls"] < 1:
            raise ValueError("Inactive solver meter")
    ledger_path = output / "draws.jsonl.gz"
    (output / "draws.partial.gz").replace(ledger_path)
    for k, counts in stats.at.items():
        if counts["slots"] != len(rows) * k:
            raise ValueError(f"Incomplete @{k} cutoff")
        counts["inputs_hit"] = len(stats.hits[k])
        counts["hit_rate"] = len(stats.hits[k]) / len(rows)
        counts["typed_repeat_rate"] = counts["typed_repeats"] / counts["typed"] if counts["typed"] else None
    report = dict(complete=True, arm=arm, inputs=len(rows), budget=BUDGET, hit_at=stats.at,
                  reasons=stats.reasons, actual_elapsed_wall_s=previous - started,
                  gpu_s=elapsed_gpu, search_setup_wall_s=started - run_started,
                  inclusive_startup_wall_s=started - invocation_started, startup_gpu_s=setup_gpu_s,
                  inclusive_elapsed_wall_s=previous - invocation_started, inclusive_gpu_s=elapsed_gpu + setup_gpu_s,
                  **counters, draws_sha256=digest(ledger_path),
                  protocol_sha256=digest(output / "protocol.json"))
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=SYMBOLIC, required=True)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    print(json.dumps(run(**vars(args), invocation_started=CLI_STARTED), indent=2))
