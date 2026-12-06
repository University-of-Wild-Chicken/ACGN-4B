#!/usr/bin/env python3
"""Replay the three full-root-residual searches against the original input and declared scopes."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile

from audit_pivot32 import (
    COMMIT,
    INPUTS,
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
from escape_families.cohort import emit_gzip, java_worker
from escape_families.stress import CARDINALITY_TESTS, stress_pair
from escape_full_root import select, totals
from escape_residual_audit import expected_seed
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
from fullmenu406_report import make_report
from pivot_attrition import sealed_support

STUDY = ROOT / "evidence/v3.6/full-menu-406"
PIVOTS = ROOT / "evidence/v3.6/pivot-search-32"
ARMS = ("rloo-discoveries", "rloo-all", "escape-all")
DATA = (
    "bounded.jsonl.gz",
    "stress.jsonl.gz",
    "pairs.jsonl.gz",
    "per-input.jsonl.gz",
    "summary.json",
)


def digest_tree(tree):
    """Same prefix-free, big-endian encoding as FormulaShape.hashInto, independently in Python."""
    h = sha256()

    def visit(node):
        label = node[0].encode()
        h.update(struct.pack(">II", len(label), len(node) - 1))
        h.update(label)
        for x in node[1:]:
            visit(x)

    visit(tree)
    return h.hexdigest()


def contains_cardinality(node):
    return node[0] == "CARDINALITY" or any(contains_cardinality(ch) for ch in node[1:])


def handoff(root):
    screen, full = root / "cpu-screen", root / "full-root"
    for line in (full / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(
            file_hash(full / name) == checksum, f"Changed full-root evidence: {name}"
        )
    inventory, all_inputs, refs, cpu = select(screen)
    require(
        list(rows(full / "inventory.jsonl.gz")) == inventory,
        "Complete root menu differs",
    )
    probes = list(rows(full / "native.jsonl.gz"))
    verified, computed = totals(inventory, probes, refs)
    sr = read(full / "summary.json")
    require(
        verified == list(rows(full / "verified.jsonl.gz"))
        and all(sr[k] == v for k, v in computed.items()),
        "Full menu verification differs",
    )
    require(
        sr["cpu_draws_sha256"] == cpu["draws_sha256"]
        and sr["cpu_decisions_sha256"] == cpu["decisions_sha256"],
        "Full-root handoff uses another CPU screen",
    )
    removed = {r["input_key"] for r in verified}
    ordered = {r["input_key"]: r for r in inventory if r["input_key"] not in removed}
    inputs = {k: r for k, r in all_inputs.items() if k in ordered}
    require(
        len(removed) == 35
        and Counter(r["origin"] for r in inputs.values())
        == {"alloy4fun": 216, "synthetic": 190},
        "Different full-menu residual",
    )
    counts = Counter(r["input_key"] for r in probes)
    warm = {k: 32 + counts[k] for k in inputs}
    visited = defaultdict(set)
    for k, r in ordered.items():
        for item in r["options"]:
            if item["normalized_candidate"] is not None and (
                item["key_evaluated"]
                or item["selection"] in ("fresh_key", "fresh_spelling_of_seen_key")
            ):
                visited[k].add(item["normalized_candidate"])
    receipts = dict(
        cpu_draws_sha256=cpu["draws_sha256"],
        cpu_protocol_sha256=cpu["protocol_sha256"],
        full_root_native_sha256=file_hash(full / "native.jsonl.gz"),
        full_root_inventory_sha256=file_hash(full / "inventory.jsonl.gz"),
        full_root_summary_sha256=file_hash(full / "summary.json"),
        full_root_verified_sha256=file_hash(full / "verified.jsonl.gz"),
        full_root_cost_sha256=file_hash(full / "cost.json"),
    )
    return inputs, refs, warm, visited, receipts


def read_arms(root, inputs, refs, warm, visited, receipts, arm_names=ARMS):
    order = sorted(inputs, key=lambda k: (expected_seed("residual-extra-v1", k), k))
    assigned = {k: 12 + int(j < 320) for j, k in enumerate(order)}
    plan = [True, True, False, False, False, False, False, False] * 5 + [
        True,
        False,
        False,
        False,
    ] * 3
    claims = defaultdict(dict)
    surface_ledger = {}
    budgets = {}
    arm_receipts = {}
    for arm in arm_names:
        directory = root / arm
        protocol = read(directory / "protocol.json")
        summary, events = load_draws(directory)
        require(
            summary["arm"] == arm == protocol["arm"]
            and summary["complete_dataset"]
            and protocol["acgn"] == COMMIT,
            "Different arm, release or incomplete cohort",
        )
        require(
            all(protocol[f] == h for f, h in receipts.items()),
            "Arm handoff receipt differs",
        )
        model = "escape-rloo" if arm == "escape-all" else "rloo"
        meta = protocol["model_metadata"]
        require(
            meta["adapter_sha256"]
            == file_hash(
                ROOT
                / "replication/adapters"
                / model
                / "adapter/adapter_model.safetensors"
            )
            and meta["condition"] == "frontier"
            and meta["adapter_algorithm"] == "RLOO"
            and meta["adapter_training_groups"] == meta["adapter_updates"] == 706
            and meta["exclusion"]
            == ("discoveries" if arm == "rloo-discoveries" else "all-sampled")
            and meta["correctness_policy"]
            == ("candis-escape" if arm == "escape-all" else "verified"),
            "Different neural policy",
        )
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            h, name = line.split("  ", 1)
            require(
                file_hash(directory / name) == h, "Changed sealed arm output " + name
            )
        allocation = read(directory / "allocation.json")
        require(
            file_hash(directory / "allocation.json") == protocol["allocation_sha256"]
            and len(allocation) == 406
            and {d["input_key"]: d["draws"] for d in allocation} == assigned,
            "Allocation changed",
        )
        neural_bodies = defaultdict(set)
        ordinals = Counter()
        probes = Counter()
        by_slot = {}
        keys = {k: set(xs) for k, xs in visited.items()}
        totals_by_input = {k: Counter() for k in inputs}
        found = set()
        borderline = 0
        for d in events:
            k = d["input_key"]
            ordinals[k] += 1
            local = ordinals[k]
            slot = d["ordinal"]
            require(
                k in inputs
                and inputs[k]["id"] == d["id"]
                and local == d["residual_slot"]
                and slot == warm[k] + local,
                "Input or warm-start ordinal differs",
            )
            is_model = d["stage"] == "model"
            require(
                local <= 4 * assigned[k] and is_model == plan[local - 1],
                "Changed neural/mutation cadence",
            )
            tally = totals_by_input[k]
            tally["slots"] += 1
            if is_model:
                probes[k] += 1
                gen = d["generation"]
                require(
                    gen["seed"]
                    == d["seed"]
                    == expected_seed("frontier-bm25-v1", k, probes[k])
                    and probes[k] == gen["model_ordinal"] == d["model_ordinal"],
                    "Unmatched model seed or draw",
                )
                tokens = tuple(gen["token_ids"])
                require(
                    tokens
                    and (tokens[-1] in meta["eos_ids"]) == gen["stopped"]
                    and (gen["stopped"] or len(tokens) == meta["horizon"]),
                    "Incomplete generated token sequence",
                )
                body = tokens[:-1] if gen["stopped"] else tokens
                repeat = body in neural_bodies[k]
                require(
                    not repeat or arm == "rloo-discoveries",
                    "A blocked exact token body recurred",
                )
                tally["exact_neural_body_repeats"] += int(repeat)
                neural_bodies[k].add(body)
                tally["neural_draws"] += 1
            if d["stage"] != "exhausted":
                n = d["normalized_candidate"]
                typed = d["typed"] is True
                require(typed == (n is not None), "Missing typed normalized key")
                if typed:
                    repeated = n in keys[k]
                    require(
                        repeated == (not d["first_output"]),
                        "Different normalized repeat history",
                    )
                    require(is_model or not repeated, "Repeated evaluated symbolic key")
                    keys[k].add(n)
                    if is_model:
                        tally["neural_typed"] += 1
                        tally["neural_typed_repeats"] += int(repeated)
            if not (d["discovery"] or d["possible_discovery"]):
                continue
            n = d["normalized_candidate"]
            surf = k, d["candidate"]
            pair = k, n
            require(
                n and n != refs[k]["source"] and n not in refs[k]["teachers"],
                "Input/teacher was flagged",
            )
            status = "verified" if d["discovery"] else "borderline"
            if surf not in surface_ledger:
                surface_ledger[surf] = dict(key=n, claims={})
            require(surface_ledger[surf]["key"] == n, "Surface normalization changed")
            # Borderline may recur under another spelling or on a cached surface; retain all slots.
            surface_ledger[surf]["claims"].setdefault(arm, []).append(
                dict(slot=slot, status=status)
            )
            if status == "verified":
                online = dict(
                    scope3=d["verification"],
                    scopes4_5=d["scopes4_5"],
                    normalized_candidate=n,
                    unresolved=d.get("unresolved_normalization") or [],
                )
                require(
                    decision(online, refs[k]) == "verified",
                    "Registered positive lacks complete native gates",
                )
            if status == "borderline":
                borderline += 1
                continue
            require(pair not in found, "Duplicate normalized discovery")
            found.add(pair)
            parent = d["parent_slot"]
            if parent == 0:
                require(
                    d["parent_key"] == refs[k]["source"] and d["parent_depth"] == 0,
                    "Wrong original parent",
                )
                ancestors = []
            else:
                require(
                    (k, parent) in by_slot
                    and parent < slot
                    and by_slot[k, parent][0] == d["parent_key"],
                    "Missing verified frontier parent",
                )
                parent_id, parent_info = by_slot[k, parent]
                ancestors = parent_info["ancestors"] + [
                    dict(
                        slot=parent,
                        normalized_candidate=parent_id,
                        stage=parent_info["stage"],
                    )
                ]
                require(
                    d["parent_depth"] == len(ancestors), "Different promotion depth"
                )
            trace = dict(
                slot=slot,
                residual_slot=local,
                stage=d["stage"],
                candidate=d["candidate"],
                parent_slot=parent,
                parent_key=d["parent_key"],
                ancestors=ancestors,
            )
            by_slot[k, slot] = n, trace
            claims[pair][arm] = trace
        require(
            {k: probes[k] for k in inputs} == assigned
            and all(ordinals[k] == 4 * assigned[k] for k in inputs),
            "Incomplete allocation",
        )
        require(
            sum(probes.values()) == summary["model_draws"] == 5192
            and sum(ordinals.values()) == summary["slots"] == 20768,
            "Budget mismatch",
        )
        require(
            len(found) == summary["discoveries"]
            and len({k for k, n in found}) == summary["inputs_hit"]
            and borderline == summary["possible"],
            "Summary and registered events differ",
        )
        budgets[arm] = totals_by_input
        arm_receipts[arm] = dict(
            draws_sha256=summary["draws_sha256"],
            protocol_sha256=summary["protocol_sha256"],
            allocation_sha256=protocol["allocation_sha256"],
        )
    return claims, surface_ledger, budgets, arm_receipts


def bounded_verdict(case, refs):
    # Save wider checks for every submitted surface, even when the scope-three gate rejects a borderline.
    # The registered decision procedure expects scopes4_5=None for such a surface.
    registered = case if eligible_at_three(case, refs) else {**case, "scopes4_5": None}
    return decision(registered, refs)


def generate_native(directory, inputs, refs, surfaces):
    verify_build(CLASSES, NORMALIZER, RELEASE)

    def bounded(norm, strict, wider):
        for (k, target), record in sorted(surfaces.items()):
            r = inputs[k]
            n = norm.normalize(r["context"], target)
            v = checked_native(strict, r, target, SEMANTIC)
            require(
                n["normalized_sha256"] == record["key"]
                and n["ast_sha256"] == v.get("candidate_ast_sha256")
                and v.get("source_ast_sha256") == refs[k]["source_ast"],
                "Independent AST/normalized key mismatch",
            )
            broad = wider.check({**r, "candidate": target})["checks"]
            yield dict(
                input_key=k,
                candidate=target,
                normalized_candidate=record["key"],
                scope3=v,
                scopes4_5=broad,
                unresolved=n.get("unresolved_obligations", []),
                claims=record["claims"],
            )

    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        wider = transfer_check.Worker(transfer_check.build(tmp, RELEASE), 60)
        stack.callback(wider.close)
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        emit_gzip(directory / "bounded.partial.gz", bounded(norm, strict, wider))
    (directory / "bounded.partial.gz").replace(directory / "bounded.jsonl.gz")

    def stressed(worker):
        for c in rows(directory / "bounded.jsonl.gz"):
            if not any(
                a["status"] == "verified" for vs in c["claims"].values() for a in vs
            ):
                continue
            k, t, n = c["input_key"], c["candidate"], c["normalized_candidate"]
            r = inputs[k]
            id_ = k + "/" + n
            parsed = worker(
                id=id_, context=r["context"], source=r["source"], candidate=t
            )
            trees = {s + "_tree": parsed[s]["tree"] for s in ("source", "candidate")}
            require(
                all(
                    parsed[s]["sha256"] == c["scope3"][s + "_ast_sha256"]
                    for s in ("source", "candidate")
                ),
                "Stress parser different from bounded verifier",
            )
            checks = stress_pair(
                worker,
                pair_id=id_,
                context=r["context"],
                source=r["source"],
                candidate=t,
                **trees,
                include_closure=False,
            )
            yield dict(
                input_key=k, candidate=t, normalized_candidate=n, **trees, checks=checks
            )

    with tempfile.TemporaryDirectory() as tmp, java_worker(Path(tmp)) as worker:
        emit_gzip(directory / "stress.partial.gz", stressed(worker))
    (directory / "stress.partial.gz").replace(directory / "stress.jsonl.gz")


def check_proof(directory, inputs, refs, surfaces):
    bounded = {}
    borderline = []
    for c in rows(directory / "bounded.jsonl.gz"):
        k, t = c["input_key"], c["candidate"]
        s = k, t
        require(
            s in surfaces
            and s not in bounded
            and c["normalized_candidate"] == surfaces[s]["key"]
            and c["claims"] == surfaces[s]["claims"],
            "Unregistered, changed or repeated proof",
        )
        require(
            c["scope3"]["source_ast_sha256"] == refs[k]["source_ast"]
            and [x["scope"] for x in c["scopes4_5"]] == [4, 5],
            "Wrong original input or absent native checks",
        )
        verdict = bounded_verdict(c, refs[k])
        credited = any(
            e["status"] == "verified" for vals in c["claims"].values() for e in vals
        )
        if credited:
            require(
                verdict == "verified",
                "Independent verification failed for credited surface",
            )
        if any(
            e["status"] == "borderline" for vals in c["claims"].values() for e in vals
        ):
            borderline.append(
                dict(
                    input_key=k,
                    candidate=t,
                    normalized_candidate=c["normalized_candidate"],
                    replay_outcome=verdict,
                )
            )
        bounded[s] = c
    require(set(bounded) == set(surfaces), "Missing a submitted surface")
    checked = {}
    for c in rows(directory / "stress.jsonl.gz"):
        k, t = c["input_key"], c["candidate"]
        s = k, t
        require(
            s not in checked
            and s in bounded
            and bounded[s]["normalized_candidate"] == c["normalized_candidate"],
            "Unregistered larger-scope probe",
        )
        require(
            all(
                digest_tree(c[tag + "_tree"])
                == bounded[s]["scope3"][tag + "_ast_sha256"]
                for tag in ("source", "candidate")
            ),
            "Stress AST hash does not match bounded surface",
        )
        selected = contains_cardinality(c["source_tree"]) or contains_cardinality(
            c["candidate_tree"]
        )
        require(
            [(v["scope"], v["bitwidth"]) for v in c["checks"]]
            == (list(CARDINALITY_TESTS) if selected else []),
            "Incomplete/different AST-selected stress grid",
        )
        outcome = []
        for v in c["checks"]:
            if "mismatch" in v:
                require(
                    v["solver"] == "sat4j" and isinstance(v["mismatch"], bool),
                    "Unrecognized native stress result",
                )
                if v["mismatch"]:
                    require(
                        isinstance(v["source"], bool)
                        and isinstance(v["candidate"], bool)
                        and v["source"] != v["candidate"]
                        and bool(v["assignments"]),
                        "Invalid concrete counterexample",
                    )
                outcome.append("counterexample" if v["mismatch"] else "unsat")
            else:
                require(
                    v["status"] in ("timeout", "worker_failure"),
                    "Unknown stress status",
                )
                outcome.append(v["status"])
        tag = (
            "outside_selection"
            if not selected
            else (
                "counterexample"
                if "counterexample" in outcome
                else (
                    "inconclusive"
                    if any(v in ("timeout", "worker_failure") for v in outcome)
                    else "passed_all_stress_bounds"
                )
            )
        )
        checked[s] = dict(outcome=tag, checks=outcome)
    expected = {
        s
        for s, r in surfaces.items()
        if any(e["status"] == "verified" for vals in r["claims"].values() for e in vals)
    }
    require(
        expected == set(checked),
        "Incomplete or extraneous coverage of credited surfaces",
    )
    return checked, borderline


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--root",
        type=Path,
        default=STUDY,
        help="fresh full-menu-406 screen, full-root and all three timed arms",
    )
    cli.add_argument(
        "--output", type=Path, help="audit destination (default: ROOT/audit)"
    )
    cli.add_argument(
        "--native",
        action="store_true",
        help="submit fresh registered and post-hoc scope queries",
    )
    args = cli.parse_args()
    audit(args.root, args.output or args.root / "audit", args.native)


def audit(root, out, native):
    inputs, refs, warm, visited, receipts = handoff(root)
    claims, surfaces, budgets, arms = read_arms(
        root, inputs, refs, warm, visited, receipts
    )
    out.mkdir(parents=True, exist_ok=True)
    if native:
        generate_native(out, inputs, refs, surfaces)
    else:
        files = {}
        for line in (out / "SHA256SUMS").read_text().splitlines():
            h, n = line.split("  ", 1)
            files[n] = h
        require(
            set(files) == set(DATA)
            and all(file_hash(out / n) == h for n, h in files.items()),
            "Archive differs from manifest",
        )
    checked, borderline = check_proof(out, inputs, refs, surfaces)
    pairs, per_input, summary = make_report(
        inputs,
        claims,
        checked,
        budgets,
        sealed_support(PIVOTS),
        ARMS,
        CARDINALITY_TESTS,
    )
    summary.update(
        acgn=COMMIT,
        audit_source_sha256={
            n: file_hash(Path(__file__).with_name(n))
            for n in ("fullmenu406_verify.py", "fullmenu406_report.py")
        },
        verifier_helper_sha256={
            f: file_hash(ROOT / f)
            for f in (
                "scripts/audit_pivot32.py",
                "scripts/escape_full_root.py",
                "scripts/escape_families/cohort.py",
                "scripts/escape_families/stress.py",
                "scripts/escape_families/EscapeTerms.java",
                "rl/equality_explorer/rewrite_normalizer.py",
                "rl/equality_explorer/score_exclusion.py",
                "rl/equality_explorer/transfer_check.py",
                "rl/equality_explorer/TransferCheck.java",
                "rl/equality_explorer/verifier.py",
                "rl/equality_explorer/FormulaShape.java",
            )
        },
        schedule_sha256=payload_hash(INPUTS / "schedules/heldout.jsonl"),
        references_sha256=file_hash(PIVOTS / "audit/references.json"),
        exact_surfaces_submitted=len(surfaces),
        credited_surfaces=len(checked),
        borderline=borderline,
        handoff=receipts,
        arm_receipts=arms,
        bounded_sha256=file_hash(out / "bounded.jsonl.gz"),
        stress_sha256=file_hash(out / "stress.jsonl.gz"),
    )
    if native:
        for file, data in (
            ("pairs.jsonl.gz", pairs),
            ("per-input.jsonl.gz", per_input),
        ):
            emit_gzip(out / file, data)
        (out / "summary.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        (out / "SHA256SUMS").write_text(
            "".join(f"{file_hash(out/n)}  {n}\n" for n in DATA)
        )
    else:
        require(
            pairs == list(rows(out / "pairs.jsonl.gz"))
            and per_input == list(rows(out / "per-input.jsonl.gz"))
            and summary == read(out / "summary.json"),
            "Recomputed audit differs from published results",
        )
    return summary


if __name__ == "__main__":
    main()
