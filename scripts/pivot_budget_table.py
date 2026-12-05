#!/usr/bin/env python3
"""Recount five exploration policies on matched per-input prefixes, or collect fresh v3.6 evidence."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
import tempfile

from audit_pivot32 import (COMMIT, INPUTS, MATCHED, ROOT, canonical, decision, eligible_at_three, expected_seed,
                           file_hash, indexed, load_ledger, normalized_menu, payload_hash, pick_parent,
                           read, require, rows, write)

POLICIES = {
    "uniform": "Uniform mutation",
    "pure": "Direct RLVR",
    "always_root": "Direct RLVR + root mutation",
    "hybrid": "Direct RLVR + fixed pivot pool",
    "accumulating": "Direct RLVR + growing pivot pool",
}
BUDGETS = (1, 4, 8, 16, 32)
EXTRA = ("pure", "accumulating")
COLUMNS = ("budget", "arm", "inputs", "draws", "model_draws", "mutation_draws", "identity_draws", "typed", "typed_repeats", "typed_repeat_rate",
           "distinct_verified", "hit_inputs", "hit_rate", "unresolved_uncredited_pairs")


def folder(run, arm):
    return run / "model32" if arm == "pure" else run / "search" / arm


def measured_arms(base, run, inputs):
    for arm in POLICIES:
        path = folder(run if arm in EXTRA else base, arm) / "draws.jsonl"
        yield arm, load_ledger(path, inputs, max(BUDGETS))


def base_evidence(base):
    receipt = read(base / "audit/receipt.json")
    require(receipt["result"]["acgn_commit"] == COMMIT and not receipt["result"]["unresolved_uncredited_pairs"],
            "Incorrect original audit")
    for name, expected in receipt["audit_files"].items():
        require(file_hash(base / "audit" / name) == expected, f"Original native evidence changed: {name}")
    refs = read(base / "audit/references.json")
    cases = {(c["input_key"], c["candidate"]): c for c in rows(base / "audit/native.jsonl")}
    require(len(cases) == receipt["result"]["native_unique_surfaces"], "Native case count differs")
    return refs, cases


def rolling_menus(base, run, inputs, refs):
    result = defaultdict(dict)
    for m in rows(base / "menus/menus.jsonl"):
        key = m["input_key"]
        result[key][refs[key]["source"]] = inputs[key]["source"], {
            "options": m["uniform32"], "keys": m["keys"], "unresolved_menu": m["unresolved_menu"]}
    for p in rows(folder(run, "accumulating") / "pivot-menus.jsonl"):
        key, parent = p["input_key"], p["parent_key"]
        require(parent not in result[key], f"Repeated accumulating parent {key} {parent}")
        result[key][parent] = p["parent_candidate"], {k: p[k] for k in ("options", "keys", "unresolved_menu")}
    return result


def native(run, base, output, arm, inputs, refs, prior):
    from rl.equality_explorer import transfer_check
    from rl.equality_explorer.exclusion_mutation import mutation_menu
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    from rl.equality_explorer.score_exclusion import checked_native
    from rl.equality_explorer.verifier import Verifier
    from rl.equality_explorer.verifier_build import verify_build

    source = folder(run, arm) / "draws.jsonl"
    draws = load_ledger(source, inputs, max(BUDGETS))
    out = output / arm
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), f"Use a fresh audit directory: {out}")
    build, release = ROOT / "build", ROOT / ".deps/acgn-v3.6"
    classes = build / "verifier/classes"
    identity = verify_build(classes, build / "normalizer", release)
    require(identity["build"]["acgn"]["commit"] == COMMIT, "Required ACGN v3.6")
    menus = rolling_menus(base, run, inputs, refs) if arm == "accumulating" else {}
    hashes, coverage = defaultdict(dict), Counter()
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        data = Path(stage)
        with ExitStack() as stack:
            norm = stack.enter_context(RewriteNormalizer(build / "normalizer", release))
            strict = stack.enter_context(Verifier(classes, release, timeout=60))
            tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="budget-audit-java-")))
            wider = transfer_check.Worker(transfer_check.build(tmp, release), 60)
            stack.callback(wider.close)
            file = stack.enter_context((data / "native.jsonl.gz").open("wb"))
            raw = stack.enter_context(gzip.GzipFile(fileobj=file, mode="wb", filename="", mtime=0))
            for key, row in inputs.items():
                ref = refs[key]
                for parent, (text, m) in menus.get(key, {}).items():
                    if parent == ref["source"]:
                        continue
                    require(norm.normalize(row["context"], text)["normalized_sha256"] == parent, "Wrong pivot text")
                    independent = normalized_menu(mutation_menu(row["context"], text), row["context"], text, norm, strict)
                    require(independent == m, f"Rolling menu differs from fresh enumeration at {key} {parent}")
                    hashes[key][parent] = sha256(canonical(m)).hexdigest()
                for text in sorted({d["candidate"] for d in draws[key]}):
                    if (key, text) in prior:
                        coverage["covered_by_original_native_replay"] += 1
                        continue
                    v = checked_native(strict, row, text, build / "semantic/classes")
                    require(v["status"] not in {"WORKER_ERROR", "TIMEOUT", "SOLVER_ERROR", "CANONICAL_ERROR",
                                                "MODULE_ERROR", "INVALID_SOURCE", "REWARDER_ERROR", "ERROR"}, v)
                    k, obligations = None, []
                    if v["typed"]:
                        n = norm.normalize(row["context"], text)
                        require(n["ast_sha256"] == v["candidate_ast_sha256"] and ref["source_ast"] == v["source_ast_sha256"],
                                "Fresh verifier checked different formulas")
                        k, obligations = n["normalized_sha256"], n.get("unresolved_obligations", [])
                    case = dict(input_key=key, candidate=text, normalized_candidate=k, unresolved=obligations,
                                scope3=v, scopes4_5=None)
                    if eligible_at_three(case, ref):
                        case["scopes4_5"] = wider.check({**row, "candidate": text})["checks"]
                    coverage[decision(case, ref)] += 1
                    raw.write(canonical(case) + b"\n")
        write(data / "menu-hashes.json", hashes)
        write(data / "receipt.json", dict(complete=True, arm=arm, acgn_commit=COMMIT, coverage=dict(coverage),
              draw_bytes_sha256=payload_hash(source), native_sha256=file_hash(data / "native.jsonl.gz"),
              dynamic_menus_sha256=file_hash(data / "menu-hashes.json"), original_native_sha256=file_hash(base / "audit/native.jsonl.gz"),
              verifier_build_sha256=file_hash(build / "verifier/build.json"),
              normalizer_build_sha256=file_hash(build / "normalizer/build.json")))
        data.rename(out)


def extension_seed(key, ordinal):
    raw = f"7493:direct-rlvr-v36-at32:{key}:{ordinal}".encode()
    return int.from_bytes(sha256(raw).digest()[:8], "little") % 2**63


def verify_generation(run, inputs, groups):
    frozen = indexed(rows(MATCHED / "generated/direct/candidates.jsonl"), "input_key")
    extended = indexed(rows(folder(run, "pure") / "generated.jsonl"), "input_key")
    require(set(extended) == set(inputs) == set(frozen), "Model generation cohort differs")
    protocol = read(folder(run, "pure") / "protocol.json")
    prior = read(MATCHED / "generated/direct/report.json")
    score = read(MATCHED / "scored/direct/summary.json")
    training = read(MATCHED / "training/direct/report.json")
    generation = read(folder(run, "pure") / "generation.json")
    expected = {"acgn_commit": COMMIT, "seed": 7493, "inputs": 649, "budget": 32, "charged_prefix": 8,
                "fresh_draws": 649*24, "open_loop": True, "adapter_sha256": training["adapter_sha256"],
                "adapter_config_sha256": training["adapter_config_sha256"], "base_revision": prior["base_revision"],
                "model_prefix_sha256": prior["ledger_sha256"], "prefix_draws_sha256": score["draws_sha256"],
                "trainer_sha256": prior["trainer_sha256"], "data_sha256": score["data_sha256"],
                "base_receipt_sha256": prior["base_receipt_sha256"],
                "schedule_sha256": payload_hash(INPUTS / "schedules/heldout.jsonl"),
                "verifier_build_sha256": score["verifier_build_sha256"], "normalizer_build_sha256": score["normalizer_sha256"]}
    expected.update({field: prior["settings"][field] for field in ("temperature","max_new_tokens","max_length")})
    require(all(protocol[k] == v for k, v in expected.items()), "Extended model, cohort or decoder protocol differs")
    require(generation["complete"] and generation["protocol_sha256"] == payload_hash(folder(run, "pure") / "protocol.json")
            and generation["ledger_sha256"] == payload_hash(folder(run, "pure") / "generated.jsonl")
            and generation["runtime"] == prior["runtime"] and generation["device"] == prior["info"]["device"],
            "Pure generation receipt differs")
    extension_streams, prefix_streams = set(), set()
    for k, row in extended.items():
        original = frozen[k]
        require(original["id"] == row["id"] == inputs[k]["id"] and original["seed"] == inputs[k]["sampling_seed"], "Wrong model input")
        require(all(row[col][:8] == original[col] and len(row[col]) == 32 for col in ("candidates", "token_ids", "stopped")),
                "Extended generation changed initial text, tokens or stopping decisions")
        seeds = [original["seed"]] * 8 + [extension_seed(k, slot) for slot in range(9, 33)]
        prefix_streams.add(seeds[0])
        extension_streams.update(seeds[8:])
        require(row["seeds"] == seeds and all(d["stage"] == "model" for d in groups[k]), "Unmatched model-only sampling")
        require(row["candidates"] == [d["candidate"] for d in groups[k]] and row["seeds"] == [d["seed"] for d in groups[k]],
                "Uncharged, reordered or missing direct model draw")
    require(len(prefix_streams) == len(inputs) and len(extension_streams) == 24 * len(inputs) and
            prefix_streams.isdisjoint(extension_streams), "Decode stream collision")
    return frozen


def verify_rolling(run, base, inputs, refs, groups, frozen, hashes):
    menus = rolling_menus(base, run, inputs, refs)
    protocol = read(folder(run, "accumulating") / "protocol.json")
    require(protocol["acgn_commit"] == COMMIT and protocol["model_slots"] == [1, 2, 9, 10, 17, 18, 25, 26]
            and protocol["adapter_sha256"] == read(MATCHED / "training/direct/report.json")["adapter_sha256"]
            and protocol["generated_sha256"] == payload_hash(MATCHED / "generated/direct/candidates.jsonl"),
            "Growing-pool model schedule or parent differs")
    for k, ds in groups.items():
        root = refs[k]["source"]
        local = menus[k]
        require({p: sha256(canonical(m)).hexdigest() for p, (_, m) in local.items() if p != root} == hashes.get(k, {}),
                "Rolling menu digest differs")
        root_menu = local[root][1]
        require(not root_menu["unresolved_menu"], "Root menu does not establish membership")
        root_keys = set(root_menu["keys"].values())
        eligible, found, cursor, parent_slots = [], set(), 0, {}
        depths = {root: 0}
        for d in ds:
            slot, stage, dest = d["ordinal"], d["stage"], d["normalized_candidate"]
            require(d["prior_parents"] == len(eligible), "Incorrect number of available parents")
            if (slot - 1) % 8 < 2:
                i = 2 * ((slot - 1) // 8) + (slot - 1) % 8
                require(stage == "model" and d["candidate"] == frozen[k]["candidates"][i] and
                        d["model_ordinal"] == i + 1 and d["seed"] == frozen[k]["seed"] and
                        d["parent_key"] == root and d["parent_slot"] == 0, "Incorrect scheduled model draw")
            else:
                parent, available, cursor = pick_parent("hybrid", root, local, found, eligible, cursor)
                seed = expected_seed(k, slot, parent)
                expected = random.Random(seed).choice(available) if available else inputs[k]["source"]
                stage_name = "pivot" if parent != root else "root" if available else "empty_identity"
                require((stage, d["parent_key"],d["parent_slot"],d["candidate"],d["seed"],d["eligible_before_draw"])
                        == (stage_name, parent, parent_slots.get(parent, 0), expected, seed, len(available)),
                        f"Rolling causal replay differs: {k} slot {slot}")
            require(d["parent_depth"] == depths[d["parent_key"]], "Incorrect parent depth")
            require(d["promoted"] == bool(d["discovery"] and dest not in root_keys and stage in {"model", "pivot"}),
                    "Incorrect parent admission")
            if d["discovery"]:
                require(dest not in found, "Duplicate credited discovery")
                found.add(dest)
                if stage in {"model", "pivot"} and dest not in root_keys:
                    eligible.append(dest)
                    parent_slots[dest] = slot
                    depths[dest] = 1 + depths[d["parent_key"]]
                    require(local[dest][0] == d["candidate"], "Rolling pivot uses wrong discovered surface")
        require(set(local) == {root, *eligible}, "Unexpected or missing promoted menu")


def supplement(run, base, evidence, arm, input_cases, groups):
    source = folder(run, arm) / "draws.jsonl"
    folder_audit = evidence / arm
    receipt = read(folder_audit / "receipt.json")
    require(receipt["complete"] and receipt["arm"] == arm and receipt["acgn_commit"] == COMMIT and
            payload_hash(source) == receipt["draw_bytes_sha256"] and file_hash(folder_audit / "native.jsonl.gz") == receipt["native_sha256"]
            and file_hash(base / "audit/native.jsonl.gz") == receipt["original_native_sha256"] and
            file_hash(folder_audit / "menu-hashes.json") == receipt["dynamic_menus_sha256"], "Extended audit receipt differs")
    extra = {(c["input_key"], c["candidate"]): c for c in rows(folder_audit / "native.jsonl")}
    distinct = {(k, d["candidate"]) for k, group in groups.items() for d in group}
    require(set(extra) == distinct-input_cases.keys(), f"Missing or superfluous native evidence for {arm}")
    return {**input_cases, **extra}


def budget_rows(arm, inputs, refs, groups, cases):
    stats = {k: Counter() for k in BUDGETS}
    ambiguous = {k: set() for k in BUDGETS}
    for key, group in groups.items():
        seen, discoveries, unsure = set(), set(), set()
        typed = repeats = 0
        allocation = Counter()
        for d in group:
            case = cases[key, d["candidate"]]
            result = decision(case, refs[key])
            dest, typed_now = case["normalized_candidate"], case["scope3"]["typed"]
            require((d["typed"], d["normalized_candidate"]) == (typed_now, dest), (arm, key, d["ordinal"]))
            if typed_now:
                require(dest is not None, "Unnormalized typed output")
                typed += 1
                repeats += dest in seen
                seen.add(dest)
            first = result == "verified" and dest not in discoveries
            require(d["discovery"] == first, f"Fresh native discovery mismatch at {arm}, {key}, {d['ordinal']}")
            if first:
                discoveries.add(dest)
            if result == "unresolved":
                unsure.add(dest)
            stage = d["stage"]
            require(stage in {"model", "pivot", "root", "empty_identity"}, "Unclassified charged slot")
            allocation[stage] += 1
            slot = d["ordinal"]
            if slot in stats:
                stats[slot].update(draws=slot, model_draws=allocation["model"],
                                   mutation_draws=allocation["pivot"]+allocation["root"], identity_draws=allocation["empty_identity"],
                                   typed=typed, typed_repeats=repeats, distinct_verified=len(discoveries),
                                   hit_inputs=int(bool(discoveries)))
                ambiguous[slot].update((key, v) for v in unsure-discoveries)
    output = []
    for b, count in stats.items():
        require(count["draws"] == len(inputs)*b and count["typed"] > 0, "Budget denominator differs")
        require(count["draws"] == sum(count[k] for k in ("model_draws", "mutation_draws", "identity_draws")),
                "Charged stages do not sum to the budget")
        output.append(dict(budget=b, arm=arm, inputs=len(inputs), **count,
                           typed_repeat_rate=count["typed_repeats"]/count["typed"], hit_rate=count["hit_inputs"]/len(inputs),
                           unresolved_uncredited_pairs=len(ambiguous[b])))
    return output


def render(records, out):
    out.mkdir(exist_ok=True, parents=True)
    write(out / "budget-table.json", {"acgn_commit": COMMIT, "budgets": BUDGETS, "arms": POLICIES, "rows": records})
    tsv = io.StringIO()
    writer = csv.DictWriter(tsv, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    (out / "budget-table.tsv").write_text(tsv.getvalue())
    text = ["# Search performance by per-input draw budget", "",
            "Each method uses the same 649 held-out predicates. Every model proposal, mutation and submitted identity counts as one draw. "
            "A discovery is a distinct verified nonteacher input/rewrite pair outside frozen CanDis v3.6, with input, teacher and prior finds compared after normalization.",
            "", "| Method | " + " | ".join(f"@{b}" for b in BUDGETS) + " |",
            "| :--- | " + " | ".join("---:" for _ in BUDGETS) + " |"]
    lookup = {(r["arm"], r["budget"]): r for r in records}
    for arm, label in POLICIES.items():
        values = [lookup[arm, b] for b in BUDGETS]
        pairs = [f"{r['distinct_verified']} / {r['hit_inputs']}" for r in values]
        text.append("| " + label + " | " + " | ".join(pairs) + " |")
    text.extend(["", "Each cell gives distinct verified rewrites / inputs with at least one discovery. Columns give the charged draws per input.",
                 "", "## Draw accounting and repeat rates", "",
                 "| Draws per input | Method | Total draws | Typed draws | Typed repeats | Repeats / typed | Distinct rewrites | Inputs with a discovery | Hit rate |",
                 "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in records:
        text.append(f"| {r['budget']} | {POLICIES[r['arm']]} | {r['draws']:,} | {r['typed']:,} | {r['typed_repeats']:,} | "
                    f"{r['typed_repeat_rate']:.2%} | {r['distinct_verified']} | {r['hit_inputs']} | {r['hit_rate']:.2%} |")
    text.extend(["", "Hit rates use all 649 inputs. Typed repeats count normalized outputs already seen among typed draws for the same input and arm. "
                 "All prefixes come from the same 32-draw trajectory for that arm. [Machine-readable counts](budget-table.tsv)", ""])
    (out / "budget-table.md").write_text("\n".join(text))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path, help="exploration-budgets bundle/run directory")
    cli.add_argument("--base-run", type=Path, default=ROOT / "evidence/v3.6/pivot-search-32")
    cli.add_argument("--native", choices=EXTRA, help="fresh JVM confirmation of this extension, then exit")
    cli.add_argument("--audit-dir", type=Path, help="fresh audit root or archive to read, default RUN/audit")
    cli.add_argument("--output", type=Path, help="write the full budget-table.{md,tsv,json} to this directory")
    args = cli.parse_args()
    sys.path.insert(0, str(ROOT))
    run, base = args.run.resolve(), args.base_run.resolve()
    audit = args.audit_dir or run / "audit"
    refs, prior = base_evidence(base)
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    require(len(inputs) == 649 and inputs.keys() == refs.keys(), "Different cohort")
    if args.native:
        native(run, base, audit, args.native, inputs, refs, prior)
        print((audit / args.native / "receipt.json").read_text(), end="")
        return
    frozen = indexed(rows(MATCHED / "generated/direct/candidates.jsonl"), "input_key")
    metrics = []
    for arm, groups in measured_arms(base, run, inputs):
        cases = prior
        if arm in EXTRA:
            cases = supplement(run, base, audit, arm, prior, groups)
        if arm == "pure":
            verify_generation(run, inputs, groups)
        elif arm == "accumulating":
            verify_rolling(run, base, inputs, refs, groups, frozen, read(audit / arm / "menu-hashes.json"))
        metrics.extend(budget_rows(arm, inputs, refs, groups, cases))
    metrics.sort(key=lambda r: (r["budget"], list(POLICIES).index(r["arm"])))
    if args.output:
        render(metrics, args.output)
    print(json.dumps(metrics, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
