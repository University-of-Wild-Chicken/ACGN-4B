"""Alternate model proposals with uniform mutation from a growing set of verified parents."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
import tempfile

from pivot_search32 import MATCHED, read_input_rows, select_mutation
from replicate import CLASSES, NORMALIZER, RELEASE, ROOT, SEED, SEMANTIC, digest, jsonl, prepare, read
from rl.equality_explorer import transfer_check
from rl.equality_explorer.exclusion_mutation import mutation_menu, write_json
from rl.equality_explorer.exclusion_oracle import ExclusionOracle
from rl.equality_explorer.mutation_membership import normalize_menu, proven_outside, root_support
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build


BASE = ROOT / "evidence/v3.6/pivot-search-32"


def emit(stream, row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream)


def explore(row, root_menu, ref, tape, norm, strict, larger):
    key = row["input_key"]
    source = (ref["source"], row["source"], 0)
    support = root_support(root_menu)
    parents = []
    menus = {}
    depths = {source[0]: 0}
    cursor = 0

    @lru_cache(None)
    def verify(text):
        return checked_native(strict, row, text, SEMANTIC)

    def transfer(_, text):
        request = {**row, "candidate": text}
        checks = larger.check(request)["checks"]
        if any(c["status"] in {"ERROR", "TIMEOUT"} for c in checks):
            checks = larger.check(request)["checks"]
        return checks

    def pool(parent):
        m = menus[parent[0]]
        return m["options"], m["keys"]

    oracle = ExclusionOracle([row], {key: ref}, lambda _, text: verify(text), norm.normalize, transfer)
    history = oracle.histories[key]
    draws = []
    for slot in range(1, 33):
        block, offset = divmod(slot - 1, 8)
        model_ordinal = None
        expected = None
        if offset < 2:
            model_ordinal = 2 * block + offset + 1
            candidate = tape["candidates"][model_ordinal - 1]
            stage, parent, seed, available = "model", source, tape["seed"], None
        else:
            stage, parent, candidate, expected, seed, available, cursor = select_mutation(
                key, slot, source, root_menu, history.found, parents, cursor, pool)
        d = oracle.score(dict(id=row["id"], input_key=key, ordinal=slot, seed=seed, candidate=candidate))
        dst = d["normalized_candidate"]
        if stage != "model" and (dst != expected or (d["exclude_body"] and not d["discovery"])):
            raise ValueError(f"Mutation does not match its selected menu entry at {key} #{slot}")
        outside = proven_outside(dst, support)
        promote = bool(d["discovery"] and outside and stage in {"model", "pivot"})
        d.update(arm="accumulating", stage=stage, parent_key=parent[0], parent_slot=parent[2],
                 parent_depth=depths[parent[0]], model_ordinal=model_ordinal,
                 eligible_before_draw=available, outside_root_menu=outside,
                 promoted=promote, prior_parents=len(parents))
        draws.append(d)
        if promote:
            # A child's menu becomes visible only after verification against the original.
            options = mutation_menu(row["context"], candidate)
            keys, unresolved = normalize_menu(options, row["context"], norm.normalize, verify)
            depths[dst] = depths[parent[0]] + 1
            menus[dst] = dict(id=row["id"], input_key=key, parent_key=dst, parent_slot=slot,
                              parent_candidate=candidate, depth=depths[dst], origin=stage,
                              options=options, keys=keys, unresolved_menu=unresolved)
            parents.append((dst, candidate, slot))
    return draws, menus.values()


def run(work, output):
    prepare(work)
    verify_build(CLASSES, NORMALIZER, RELEASE)
    base = read(BASE / "search/protocol.json")
    gen = read(MATCHED / "generated/direct/report.json")
    schedule = work / "schedules/heldout.jsonl"
    if not (gen["complete"] and gen["parent_adapter_sha256"] == base["adapter_sha256"]
            and gen["ledger_sha256"] == base["generated_sha256"]
            and digest(schedule) == base["schedule_sha256"]
            and digest(CLASSES.parent / "build.json") == base["verifier_build_sha256"]
            and digest(NORMALIZER / "build.json") == base["normalizer_build_sha256"]):
        raise ValueError("Frozen model, schedule or solver inputs differ")
    tapes = read_input_rows(MATCHED / "generated/direct/candidates.jsonl.gz", gen["ledger_sha256"])
    menus = read_input_rows(BASE / "menus/menus.jsonl.gz", base["menu_sha256"])
    ref_file = BASE / "search/references.json"
    if digest(ref_file) != read(BASE / "search/comparison.json")["references_sha256"]:
        raise ValueError("Source and teacher references differ")
    refs = read(ref_file)
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(acgn_commit=base["acgn_commit"], seed=SEED, input_count=649, budget=32,
                    model_slots=[1, 2, 9, 10, 17, 18, 25, 26], adapter_sha256=base["adapter_sha256"],
                    generated_sha256=gen["ledger_sha256"], menu_sha256=base["menu_sha256"],
                    schedule_sha256=digest(schedule), reference_sha256=digest(ref_file),
                    source_sha256=digest(Path(__file__)), select_mutation_module_sha256=digest(ROOT / "scripts/pivot_search32.py"),
                    parent_policy="Promote each first verified outside-root model proposal or pivot child, in draw order, and cycle over eligible menus.",
                    empty_menu=base["empty_menu"], mutation_stream=base["mutation_stream"])
    write_json(output / "protocol.json", protocol)
    stages = Counter()
    depths = Counter()
    totals = Counter()
    with ExitStack() as stack:
        scratch = stack.enter_context(tempfile.TemporaryDirectory())
        worker = transfer_check.Worker(transfer_check.build(scratch, RELEASE), 60)
        stack.callback(worker.close)
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        verifier = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        ledger = stack.enter_context((output / "draws.partial").open("x"))
        index = stack.enter_context((output / "pivot-menus.partial").open("x"))
        for i, (row, menu, tape) in enumerate(zip(jsonl(schedule), menus, tapes, strict=True), 1):
            if (any((r["id"], r["input_key"]) != (row["id"], row["input_key"]) for r in (menu, tape))
                    or tape["seed"] != row["sampling_seed"] or len(tape["candidates"]) != 8):
                raise ValueError("Incorrect input alignment or model prefix")
            draws, additions = explore(row, menu, refs[row["input_key"]], tape, norm, verifier, worker)
            totals.update(inputs=1, hits=int(any(d["discovery"] for d in draws)))
            for d in draws:
                emit(ledger, d)
                stages[d["stage"]] += 1
                totals.update(draws=1, discoveries=int(d["discovery"]), promoted=int(d["promoted"]),
                              typed=int(d["typed"] is True), typed_repeats=int(d["typed"] and not d["first_output"]))
            for parent in additions:
                emit(index, parent)
                depths[parent["depth"]] += 1
            if i % 100 == 0:
                print(f"Scored {i}/649 inputs", flush=True)
    if totals["draws"] != 649 * 32 or stages["model"] != 649 * 8:
        raise ValueError("Incomplete draw budget")
    (output / "draws.partial").replace(output / "draws.jsonl")
    (output / "pivot-menus.partial").replace(output / "pivot-menus.jsonl")
    summary = dict(complete=True, **totals, stages=stages, promoted_by_depth=dict(depths),
                   draws_sha256=digest(output / "draws.jsonl"), menus_sha256=digest(output / "pivot-menus.jsonl"),
                   protocol_sha256=digest(output / "protocol.json"))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.work, args.output)
