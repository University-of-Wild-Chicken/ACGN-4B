#!/usr/bin/env python3
"""Allocate a fixed neural budget after a complete CPU multi-hop screen and continue its search histories."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import tempfile
import time

from replicate import CLASSES, NORMALIZER, RELEASE, ROOT, SEED, digest, jsonl, prepare, read
from frontier_costs import read_arm
from frontier_meter import FIELDS, meter
from frontier_search import BASE, BUDGET, Frontier, proposal_key
from pivot_search32 import read_input_rows
from rl.equality_explorer import transfer_check
from rl.equality_explorer.exclusion_mutation import write_json
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.train import stable_seed
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

GPU_DRAWS = 5192
WARM_FIELDS = (
    "id",
    "input_key",
    "candidate",
    "ordinal",
    "stage",
    "typed",
    "status",
    "reason",
    "discovery",
    "possible_discovery",
    "normalized_candidate",
    "exclude_body",
)


def allocate(keys, draws):
    """Allocate the remainder independently of all neural outcomes and input origins."""
    if not keys or len(set(keys)) != len(keys) or draws < len(keys):
        raise ValueError("Expected distinct eligible keys and at least one draw for each")
    equal, extra = divmod(draws, len(keys))
    ranked = sorted(keys, key=lambda k: (stable_seed(SEED, "residual-extra-v1", k), k))
    extras = set(ranked[:extra])
    return {key: equal + int(key in extras) for key in keys}


def schedule_slots(guaranteed, assigned, *, paired_rounds=None):
    """Two neural slots then six mutations; the odd common probe and the extra probe each get three."""
    if assigned not in {guaranteed, guaranteed + 1} or guaranteed < 1:
        raise ValueError("Invalid balanced allocation")
    pairs = guaranteed // 2 if paired_rounds is None else paired_rounds
    if not 0 <= pairs <= guaranteed // 2:
        raise ValueError("Paired rounds exceed the common probe budget")
    slots = []
    for pair in range(pairs):
        slots.extend((2 * pair + 1, 2 * pair + 2, None, None, None, None, None, None))
    for ordinal in range(2 * pairs + 1, assigned + 1):
        slots.extend((ordinal, None, None, None))
    return slots


@dataclass
class Screen:
    protocol: dict
    summary: dict
    residual: list
    prefix: dict
    budgets: dict
    menus: dict
    references: dict
    full_root: dict | None = None


def load_screen(directory, schedule):
    references = read(BASE / "search/references.json")
    protocol, summary, _, _ = read_arm(directory, references)
    inputs = {r["input_key"]: r for r in schedule}
    pin = read(BASE / "search/protocol.json")
    if (
        protocol["arm"] != "symbolic-multi"
        or summary["arm"] != "symbolic-multi"
        or len(inputs) != len(schedule)
        or len(schedule) != protocol["cohort"]
        or len(inputs) != len(references)
        or protocol["budget"] != BUDGET
        or summary["budget"] != BUDGET
        or protocol["model_slots"]
        or summary["gpu_s"] != 0
        or protocol["acgn"] != pin["acgn_commit"]
        or protocol["schedule_sha256"] != pin["schedule_sha256"]
        or protocol["menu_sha256"] != pin["menu_sha256"]
        or protocol["verifier_sha256"] != pin["verifier_build_sha256"]
        or protocol["normalizer_sha256"] != pin["normalizer_build_sha256"]
    ):
        raise ValueError("The CPU screen must match the complete frozen multi-hop protocol")
    menus = {
        r["input_key"]: r for r in read_input_rows(BASE / "menus/menus.jsonl.gz", protocol["menu_sha256"])
    }
    prefix, hits = defaultdict(list), set()
    with gzip.open(directory / "draws.jsonl.gz", "rt") as stream:
        for d in map(json.loads, stream):
            key = d["input_key"]
            if (
                inputs[key]["id"] != d["id"]
                or menus[key]["id"] != d["id"]
                or d["ordinal"] != len(prefix[key]) + 1
            ):
                raise ValueError("CPU handoff ledger has an unexpected input or ordinal")
            if d["discovery"]:
                hits.add(key)
            prefix[key].append({k: d.get(k) for k in WARM_FIELDS})
    if (
        set(inputs) != set(prefix)
        or any(len(ds) != BUDGET for ds in prefix.values())
        or len(hits) != summary["hit_at"][str(BUDGET)]["inputs_hit"]
    ):
        raise ValueError("Incomplete CPU handoff")
    residual = [r for r in schedule if r["input_key"] not in hits]
    keys = [r["input_key"] for r in residual]
    return Screen(
        protocol,
        summary,
        residual,
        {k: prefix[k] for k in keys},
        allocate(keys, GPU_DRAWS),
        menus,
        references,
    )


def handoff(state, prefix, budget, policy):
    """Restore the observed verdicts and root pool without submitting CPU candidates again."""
    key = state.key
    h = state.oracle.histories[key]
    if len(prefix) < BUDGET:
        raise ValueError("Incomplete capped CPU prefix")
    for d in prefix:
        allowed_stages = {"root", "exhausted"} if d["ordinal"] <= BUDGET else {"uncapped-root"}
        if (
            d["input_key"] != key
            or d["ordinal"] != h.next_ordinal
            or d["discovery"]
            or d["stage"] not in allowed_stages
        ):
            raise ValueError("Only a contiguous, zero-hit symbolic prefix may be resumed")
        if d["stage"] == "exhausted":
            h.next_ordinal += 1
            continue
        identity = proposal_key(d["candidate"], d["normalized_candidate"])
        if identity in state.seen and (d["stage"] != "uncapped-root" or d["candidate"].strip() in h.evidence):
            raise ValueError("Repeated CPU key in the handoff")
        state.seen.add(identity)
        h.observe(d)
        policy.observe(d)
    if h.next_ordinal != len(prefix) + 1 or h.found:
        raise ValueError("CPU prefix did not reach the registered handoff boundary")
    state.oracle.budget = len(prefix) + budget
    # The CPU stage generated and validated this root menu against the sealed receipt.
    state.unbuilt.clear()
    for spelling in state.frozen_menu["uniform32"]:
        normalized = state.frozen_menu["keys"][spelling]
        identity = proposal_key(spelling, normalized)
        if identity not in state.seen:
            state.pool.setdefault(identity, (spelling, normalized, state.source))


@dataclass(frozen=True)
class NativeSearch:
    release: Path
    classes: Path
    normalizer: Path
    engine: type
    registration: str
    runner: Path


def run_residual(args, policy, screen, metadata, invoked, *, runtime=None):
    seed = getattr(args, "search_seed", SEED)
    frontier_type = Frontier
    classes, normalizer, release = CLASSES, NORMALIZER, RELEASE
    runner = ROOT / "scripts/full_menu_multiseed.py"
    if runtime is not None:
        classes, normalizer, release = runtime.classes, runtime.normalizer, runtime.release
        frontier_type, registration, runner = runtime.engine, runtime.registration, runtime.runner
    elif seed != SEED:
        from full_menu_multiseed import registered_seed, seeded_frontier
        registration = registered_seed(seed)
        frontier_type = seeded_frontier(seed)
    verify_build(classes, normalizer, release)
    if (
        digest(classes.parent / "build.json") != screen.protocol["verifier_sha256"]
        or digest(normalizer / "build.json") != screen.protocol["normalizer_sha256"]
    ):
        raise ValueError("The residual verifier differs from the CPU screen")
    checkpoint = "rloo" if metadata["adapter_algorithm"] == "RLOO" else "ordered"
    if metadata["correctness_policy"] == "candis-escape":
        checkpoint = "escape"
    suffix = "all" if args.exclusion == "all-sampled" else "discoveries"
    arm = f"{checkpoint}-{suffix}" if screen.full_root else f"residual-{checkpoint}-{suffix}"
    if args.condition == "open":
        arm += "-open"
    rows = screen.residual[: args.limit]
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    keys = [r["input_key"] for r in rows]
    common = min(screen.budgets.values())
    plans = {k: schedule_slots(common, screen.budgets[k], paired_rounds=5 if screen.full_root else None) for k in keys}
    sources = [
        Path(__file__),
        ROOT / "scripts/frontier_search.py",
        ROOT / "scripts/frontier_model.py",
        ROOT / "scripts/frontier_meter.py",
        ROOT / "rl/equality_explorer/exclusion_oracle.py",
        ROOT / "rl/equality_explorer/exclusion_decode.py",
    ]
    write_json(
        output / "allocation.json",
        [
            dict(id=row["id"], input_key=row["input_key"], draws=screen.budgets[row["input_key"]])
            for row in screen.residual
        ],
    )
    protocol = dict(
        arm=arm,
        cohort=len(rows),
        all_residual=len(screen.residual),
        budget=GPU_DRAWS,
        allocation_sha256=digest(output / "allocation.json"),
        batch_size=args.batch_size,
        cpu_draws_sha256=screen.summary["draws_sha256"],
        cpu_protocol_sha256=screen.summary["protocol_sha256"],
        cpu_budget=BUDGET,
        seed=seed,
        model_metadata=metadata,
        source_sha256={p.name: digest(p) for p in sources},
        selection="Zero credited discoveries after every input completes its 32 CPU slots.",
        allocation="Even shares; extra draws go to lowest stable_seed(7493, residual-extra-v1, input_key).",
        cadence="Pairs of neural draws followed by six mutations; individual tail draws receive three mutations each.",
        handoff="Carry every CPU exact verdict, observed normalized key, spelling, and unevaluated root option.",
        **{
            k: screen.protocol[k]
            for k in (
                "acgn",
                "schedule_sha256",
                "menu_sha256",
                "references_sha256",
                "verifier_sha256",
                "normalizer_sha256",
            )
        },
    )
    if screen.full_root:
        protocol.update(**screen.full_root["protocol"],
                        selection="Zero credited discoveries after the capped CPU screen and every eligible uncapped spelling.",
                        cadence="Five rounds of two probes and six mutations, then individual probes followed by three mutations.",
                        handoff="Carry all scored spellings and normalized keys from both CPU stages; resume from each input's own next ordinal.")
    if seed != SEED:
        protocol.update(allocation_seed=SEED, registered_protocol_sha256=registration,
                        multiseed_runner_sha256=digest(runner))
    write_json(output / "protocol.json", protocol)
    counts, hits = Counter(), set()
    elapsed_gpu = 0.0
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        larger = transfer_check.Worker(transfer_check.build(scratch, release), 60)
        stack.callback(larger.close)
        snapshot = stack.enter_context(meter(scratch, release))
        norm = stack.enter_context(RewriteNormalizer(normalizer, release))
        strict = stack.enter_context(Verifier(classes, release, 60))
        ledger = stack.enter_context(gzip.open(output / "draws.partial.gz", "xt", compresslevel=3))
        started = previous = time.monotonic()
        counters = snapshot()
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            states = []
            for row in batch:
                key = row["input_key"]
                state = frontier_type(row, screen.menus[key], screen.references[key], strict, norm, larger, True)
                handoff(state, screen.prefix[key], len(plans[key]), policy)
                if screen.full_root and state.pool:
                    raise ValueError("Untried filtered root candidate after complete root screen")
                states.append(state)
            for local in range(1, max(len(plans[s.key]) for s in states) + 1):
                active = [s for s in states if local <= len(plans[s.key])]
                ordinals = {plans[s.key][local - 1] for s in active}
                if len(ordinals) != 1:
                    raise ValueError("Variable budgets must share an identical scheduling prefix")
                neural = ordinals.pop()
                slots = {s.key: len(screen.prefix[s.key]) + local for s in active}
                generation_wall = 0.0
                proposals = [None] * len(active)
                if neural is not None:
                    before = time.monotonic()
                    proposals = policy.generate_many([s.request(neural, slots[s.key]) for s in active])
                    generation_wall = time.monotonic() - before
                    elapsed_gpu += sum(p["gpu_s"] for p in proposals)
                for i, (s, proposal) in enumerate(zip(active, proposals, strict=True)):
                    d = s.step(slots[s.key], proposal)
                    policy.observe(d)
                    now_counts, now = snapshot(), time.monotonic()
                    d.update(
                        arm=arm,
                        residual_slot=local,
                        model_ordinal=neural,
                        inclusive_cumulative_wall_s=now - invoked,
                        inclusive_cumulative_gpu_s=elapsed_gpu + metadata["startup_gpu_s"],
                        cumulative_wall_s=now - started,
                        cumulative_gpu_s=elapsed_gpu,
                        cumulative_sat_calls=now_counts["sat_calls"],
                        gpu_s=proposal["gpu_s"] if proposal else 0.0,
                        wall_s=now
                        - previous
                        + generation_wall / len(active)
                        - (generation_wall if i == 0 else 0.0),
                        **{k: now_counts[k] - counters[k] for k in FIELDS},
                    )
                    print(json.dumps(d, allow_nan=False, separators=(",", ":")), file=ledger)
                    counts.update(
                        slots=1,
                        model_draws=int(neural is not None),
                        executed=int(d["stage"] != "exhausted"),
                        discoveries=int(d["discovery"]),
                        possible=int(d["possible_discovery"]),
                        typed=int(d["typed"] is True),
                        typed_repeats=int(d["typed"] is True and not d["first_output"]),
                    )
                    if d["discovery"]:
                        hits.add(s.key)
                    previous, counters = now, now_counts
            ledger.flush()
            if (start // args.batch_size) % 4 == 0:
                print(
                    f"{arm}: {start + len(batch)}/{len(rows)} residual inputs, {counts['model_draws']} neural draws",
                    flush=True,
                )
        if not (
            counts["model_draws"] == sum(screen.budgets[k] for k in keys)
            and counts["slots"] == 4 * counts["model_draws"]
            and counters["sat_calls"] > 0
        ):
            raise ValueError("Residual run did not use the assigned neural and mutation budgets")
    ledger_path = output / "draws.jsonl.gz"
    (output / "draws.partial.gz").replace(ledger_path)
    wall = previous - invoked
    cpu = screen.summary
    gpu = elapsed_gpu + metadata["startup_gpu_s"]
    summary = dict(
        complete=True,
        complete_dataset=len(keys) == len(screen.residual),
        arm=arm,
        inputs=len(keys),
        **counts,
        inputs_hit=len(hits),
        **counters,
        draws_sha256=digest(ledger_path),
        protocol_sha256=digest(output / "protocol.json"),
        gpu_s=elapsed_gpu,
        inclusive_gpu_s=gpu,
        reserved_gpu_s=wall - metadata["gpu_allocation_start_offset_s"],
        actual_elapsed_wall_s=previous - started,
        inclusive_startup_wall_s=started - invoked,
        startup_gpu_s=metadata["startup_gpu_s"],
        inclusive_elapsed_wall_s=wall,
        cpu_screen=dict(
            wall_s=cpu["inclusive_elapsed_wall_s"],
            sat_calls=cpu["sat_calls"],
            gpu_s=0.0,
            discoveries=cpu["hit_at"][str(BUDGET)]["discoveries"],
            inputs_hit=cpu["hit_at"][str(BUDGET)]["inputs_hit"],
        ),
    )
    if summary["complete_dataset"]:
        summary["end_to_end"] = dict(
            allocated_slots=BUDGET * cpu["inputs"] + counts["slots"],
            wall_s=cpu["inclusive_elapsed_wall_s"] + wall,
            sat_calls=cpu["sat_calls"] + counters["sat_calls"],
            gpu_s=gpu,
            discoveries=summary["cpu_screen"]["discoveries"] + counts["discoveries"],
            inputs_hit=summary["cpu_screen"]["inputs_hit"] + len(hits),
        )
    if screen.full_root:
        extra = summary["full_root_screen"] = screen.full_root["cost"]
        if summary["complete_dataset"]:
            endpoint = summary["end_to_end"]
            endpoint["allocated_slots"] += extra["checked_spellings"]
            for field in ("wall_s", "sat_calls", "discoveries", "inputs_hit"):
                endpoint[field] += extra[field]
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--screen", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True)
    args = cli.parse_args()
    prepare(args.work)
    screen = load_screen(args.screen, list(jsonl(args.work / "schedules/heldout.jsonl")))
    print(
        json.dumps(
            dict(
                residual_inputs=len(screen.residual),
                draws=sum(screen.budgets.values()),
                draws_per_input=dict(Counter(screen.budgets.values())),
            ),
            indent=2,
        )
    )
