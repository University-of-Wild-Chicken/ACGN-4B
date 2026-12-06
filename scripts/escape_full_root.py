#!/usr/bin/env python3
"""Test every remaining eligible spelling of the unfiltered one-edit generator on the CPU residual."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from hashlib import sha256
import json
import sys
import tempfile
import time

from audit_pivot32 import (
    COMMIT,
    INPUTS,
    canonical,
    ROOT,
    decision,
    eligible_at_three,
    file_hash,
    indexed,
    payload_hash,
    read,
    require,
    rows,
)
from escape_baseline import load_draws
from escape_families.cohort import emit_gzip
from frontier_discoveries import (
    CLASSES,
    NORMALIZER,
    RELEASE,
    SEMANTIC,
    RewriteNormalizer,
    Verifier,
    checked_native,
    transfer_check,
    verify_build,
)
from frontier_meter import FIELDS, meter
from pivot_attrition import sealed_support
from rl.equality_explorer.proposals import proposal_candidates

PIN = ROOT / "evidence/v3.6/pivot-search-32"
SCREEN = ROOT / "evidence/v3.6/escape-residual/cpu-screen"
DEFAULT = ROOT / "evidence/v3.6/escape-full-root"
TEST = ("fresh_key", "fresh_spelling_of_seen_key")


CPU_DECISION_FIELDS = (
    "id",
    "candidate",
    "normalized_candidate",
    "stage",
    "typed",
    "status",
    "reason",
    "first_output",
    "discovery",
    "possible_discovery",
    "parent_key",
    "parent_slot",
    "parent_depth",
    "eligible_before_draw",
)


def cpu_decisions(draws):
    """Hash each input/ordinal decision independent of global batching, timing and instrumentation."""
    by_position = {}
    for d in draws:
        slot = d["input_key"], d["ordinal"]
        require(slot not in by_position, "Duplicate CPU decision")
        by_position[slot] = [d[k] for k in CPU_DECISION_FIELDS]
    return sha256(
        canonical([[key, i, *by_position[key, i]] for key, i in sorted(by_position)])
    ).hexdigest()


def select(screen=SCREEN):
    sealed_support(PIN)
    schedule = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    refs = read(PIN / "audit/references.json")
    require(
        file_hash(PIN / "audit/references.json")
        == read(PIN / "audit/receipt.json")["audit_files"]["references.json"],
        "Changed exclusions",
    )
    old = indexed(rows(PIN / "menus/menus.jsonl"), "input_key")
    extra = indexed(rows(PIN / "menus/raw-extra-options.jsonl"), "input_key")
    cpu, stream = load_draws(screen)
    draws = list(stream)
    reference, known = load_draws(SCREEN)
    require(
        cpu["protocol_sha256"] == reference["protocol_sha256"],
        "The supplied CPU screen protocol differs from the registered one",
    )
    identity = cpu_decisions(draws)
    if cpu["draws_sha256"] != reference["draws_sha256"]:
        require(
            identity == cpu_decisions(known),
            "CPU decisions changed relative to the registered screen",
        )
    cpu = {**cpu, "decisions_sha256": identity}
    seen = defaultdict(dict)
    hits = set()
    lengths = Counter()
    for d in draws:
        k = d["input_key"]
        lengths[k] += 1
        require(d["ordinal"] == lengths[k], "Invalid CPU ordinal")
        if d["candidate"] is not None:
            seen[k][d["candidate"]] = d["normalized_candidate"]
        require(not d["possible_discovery"], "Unresolved capped CPU discovery")
        if d["discovery"]:
            hits.add(k)
    require(
        len(hits) == 208
        and set(lengths) == set(schedule)
        and set(lengths.values()) == {32},
        "Wrong residual",
    )
    inventory = []
    for key, row in sorted(schedule.items()):
        if key in hits:
            continue
        checked = seen[key]
        evaluated = set(checked.values())
        capped = old[key]
        merged = {**capped["keys"], **extra.get(key, {}).get("keys", {})}
        offered = set(capped["uniform32"])
        complete = proposal_candidates(row["source"], limit=sys.maxsize)
        require(
            len(complete) == len(set(complete)) and set(complete) == set(merged),
            "Raw menu enumeration changed",
        )
        items = []
        for text in complete:
            norm = merged[text]
            if norm is None:
                state = "untyped"
            elif norm == refs[key]["source"]:
                state = "input_key"
            elif norm in refs[key]["teachers"]:
                state = "teacher_key"
            elif text in checked:
                state = "already_evaluated_spelling"
            elif norm in evaluated:
                state = TEST[1]
            else:
                state = TEST[0]
            items.append(
                dict(
                    candidate=text,
                    normalized_candidate=norm,
                    in_uniform32=text in offered,
                    key_evaluated=norm is not None and norm in evaluated,
                    spelling_evaluated=text in checked,
                    selection=state,
                )
            )
        require(
            all(t in merged and merged[t] == v for t, v in checked.items()),
            "CPU candidate absent from root menu",
        )
        require(
            all(i["selection"] != TEST[0] or not i["in_uniform32"] for i in items),
            "A new root key remained in the eligible menu",
        )
        inventory.append(
            dict(input_key=key, id=row["id"], origin=row["origin"], options=items)
        )
    return inventory, schedule, refs, cpu


def publish_json(path, x):
    path.write_text(json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n")


def score(directory, inventory, schedule, refs):
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stamp = time.monotonic()
        verify_build(CLASSES, NORMALIZER, RELEASE)
        wider = transfer_check.Worker(transfer_check.build(scratch, RELEASE), 60)
        stack.callback(wider.close)
        snapshot = stack.enter_context(meter(scratch, RELEASE))
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        begin = time.monotonic()
        result = []
        for row in inventory:
            key = row["input_key"]
            r = schedule[key]
            for entry in row["options"]:
                if entry["selection"] not in TEST:
                    continue
                candidate = entry["candidate"]
                pre = snapshot()
                tick = time.monotonic()
                n = norm.normalize(r["context"], candidate)
                require(
                    n["normalized_sha256"] == entry["normalized_candidate"]
                    and not n.get("unresolved_obligations"),
                    "Changed normalized proposal",
                )
                v = checked_native(strict, r, candidate, SEMANTIC)
                require(
                    v.get("candidate_ast_sha256") == n["ast_sha256"]
                    and v.get("source_ast_sha256") == refs[key]["source_ast"],
                    "Wrong native source or output AST",
                )
                require(
                    v["status"]
                    not in {
                        "TIMEOUT",
                        "WORKER_ERROR",
                        "ERROR",
                        "SOLVER_ERROR",
                        "MODULE_ERROR",
                        "INVALID_SOURCE",
                        "REWARDER_ERROR",
                    },
                    "Native verifier failed: " + v["status"],
                )
                proof = dict(
                    input_key=key,
                    **entry,
                    scope3=v,
                    scopes4_5=None,
                    unresolved=n.get("unresolved_obligations", []),
                )
                if eligible_at_three(proof, refs[key]):
                    proof["scopes4_5"] = wider.check({**r, "candidate": candidate})[
                        "checks"
                    ]
                proof["decision"] = decision(proof, refs[key])
                after = snapshot()
                proof["cost"] = {k: after[k] - pre[k] for k in FIELDS}
                proof["wall_s"] = time.monotonic() - tick
                result.append(proof)
        elapsed = time.monotonic()
        clocks = dict(
            inclusive_native_wall_s=elapsed - stamp,
            scoring_wall_s=elapsed - begin,
            **snapshot(),
        )
    emit_gzip(directory / "native.jsonl.gz", result)
    publish_json(directory / "cost.json", clocks)


def totals(inventory, data, refs):
    matched = {(r["input_key"], r["candidate"]): r for r in data}
    require(len(matched) == len(data), "Duplicate checked spelling")
    positive = {}
    census = Counter()
    menu_sets = defaultdict(set)
    hist = defaultdict(Counter)
    aliases = defaultdict(set)
    by_group = {}
    covered = set()
    for row in inventory:
        key = row["input_key"]
        for item in row["options"]:
            n = item["normalized_candidate"]
            s = item["candidate"]
            g = item["selection"]
            census["raw_spellings"] += 1
            if not item["in_uniform32"]:
                census["extra_spellings"] += 1
            subset = "filtered" if item["in_uniform32"] else "extra"
            hist[g][subset + "_spellings"] += 1
            if n is not None:
                for pool in ("all", subset):
                    menu_sets[pool, "all"].add((key, n))
                    if not item["key_evaluated"]:
                        menu_sets[pool, "key_unseen"].add((key, n))
                        if g in ("input_key", "teacher_key", "fresh_key"):
                            menu_sets[pool, "key_unseen_" + g].add((key, n))
            if not item["spelling_evaluated"]:
                census["all_unevaluated_spellings"] += 1
            aliases[g, "all"].add((key, n) if n is not None else (key, None, s))
            aliases[g, subset].add((key, n) if n is not None else (key, None, s))
            if g not in TEST:
                continue
            idx = (key, s)
            require(idx in matched, "Missing test surface")
            r = matched[idx]
            covered.add(idx)
            require(
                all(r[k] == v for k, v in item.items())
                and decision(r, refs[key]) == r["decision"],
                "Changed test case",
            )
            hist[g][r["decision"] + "_spellings"] += 1
            if r["decision"] == "verified":
                d = positive.setdefault(
                    (key, n),
                    dict(
                        input_key=key,
                        normalized_candidate=n,
                        id=row["id"],
                        origin=row["origin"],
                        selection=g,
                        verified_spellings=[],
                    ),
                )
                require(d["selection"] == g, "One normalized key in two test strata")
                d["verified_spellings"].append(s)
    require(set(matched) == covered, "Unregistered surface")
    for cat, h in hist.items():
        for group in ("all", "filtered", "extra"):
            ks = aliases[cat, group]
            h[group + "_inputs"] = len({p[0] for p in ks})
            h[group + "_typed_keys"] = sum(p[1] is not None for p in ks)
    for (pool, stratum), pairs in sorted(menu_sets.items()):
        census[pool + "_" + stratum + "_typed_keys"] = len(pairs)
        census[pool + "_" + stratum + "_input_count"] = len({k for k, n in pairs})
    for scope in ("fresh_key", "fresh_spelling_of_seen_key", "all"):
        group = [
            r for r in positive.values() if scope == "all" or r["selection"] == scope
        ]
        by_group[scope] = {}
        for origin in ("all", "alloy4fun", "synthetic"):
            sub = [r for r in group if origin == "all" or r["origin"] == origin]
            total = sum(origin == "all" or r["origin"] == origin for r in inventory)
            by_group[scope][origin] = dict(
                rewrites=len(sub),
                hit_inputs=len({r["input_key"] for r in sub}),
                remaining_inputs=total - len({r["input_key"] for r in sub}),
            )
    return sorted(
        positive.values(), key=lambda p: (p["input_key"], p["normalized_candidate"])
    ), dict(
        residual_inputs=len(inventory),
        menu=dict(census),
        strata=hist,
        positives=by_group,
    )


def run(directory, native, screen=SCREEN):
    started = time.monotonic()
    inventory, schedule, refs, cpu = select(screen)
    preparation_s = time.monotonic() - started
    directory.mkdir(parents=True, exist_ok=True)
    if native:
        emit_gzip(directory / "inventory.jsonl.gz", inventory)
        score(directory, inventory, schedule, refs)
        cost = read(directory / "cost.json")
        cost.update(
            selection_and_provenance_wall_s=preparation_s,
            through_native_ledger_wall_s=time.monotonic() - started,
        )
        publish_json(directory / "cost.json", cost)
    else:
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            hashval, name = line.split("  ", 1)
            require(file_hash(directory / name) == hashval, "Changed archive " + name)
    require(
        list(rows(directory / "inventory.jsonl.gz")) == inventory,
        "Corpus or complete generator changed",
    )
    data = list(rows(directory / "native.jsonl.gz"))
    positive, summary = totals(inventory, data, refs)
    cost = read(directory / "cost.json")
    require(
        all(sum(r["cost"][f] for r in data) == cost[f] for f in FIELDS),
        "Cost ledger does not reconcile",
    )
    summary.update(
        acgn_commit=COMMIT,
        cpu_draws_sha256=cpu["draws_sha256"],
        cpu_protocol_sha256=cpu["protocol_sha256"],
        cpu_decisions_sha256=cpu["decisions_sha256"],
        schedule_sha256=payload_hash(INPUTS / "schedules/heldout.jsonl"),
        references_sha256=file_hash(PIN / "audit/references.json"),
        menu_sha256=payload_hash(PIN / "menus/menus.jsonl"),
        extra_sha256=payload_hash(PIN / "menus/raw-extra-options.jsonl"),
        cost=cost,
        script_sha256=file_hash(Path(__file__)),
    )
    if native:
        emit_gzip(directory / "verified.jsonl.gz", positive)
        publish_json(directory / "summary.json", summary)
        files = [
            "inventory.jsonl.gz",
            "native.jsonl.gz",
            "verified.jsonl.gz",
            "cost.json",
            "summary.json",
        ]
        (directory / "SHA256SUMS").write_text(
            "".join(f"{file_hash(directory/f)}  {f}\n" for f in files)
        )
    else:
        require(
            positive == list(rows(directory / "verified.jsonl.gz"))
            and summary == read(directory / "summary.json"),
            "Archived counts differ",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    cli.add_argument(
        "--screen",
        type=Path,
        default=SCREEN,
        help="Completed timed CPU screen to continue or replay",
    )
    cli.add_argument("--output", type=Path, default=DEFAULT)
    args = cli.parse_args()
    run(args.output, args.native, args.screen)
