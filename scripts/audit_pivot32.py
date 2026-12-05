#!/usr/bin/env python3
"""Replay the 8-model + 24-mutation experiment and its two 32-slot controls.

Native mode independently rebuilds the menus and checks every sampled surface.
--offline reads the resulting frozen evidence and needs only the standard library.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MATCHED = ROOT / "evidence/v3.6/matched-706"
INPUTS = ROOT / "replication/inputs"
ARMS = ("hybrid", "always_root", "uniform")
COMMIT = "444c4079f8b67f2d4940ed660662fef755d70487"


def require(value, message):
    if not value:
        raise ValueError(str(message))


def stream(path):
    if path.exists() and path.suffix != ".gz":
        return path.open("rb")
    gz = path if path.suffix == ".gz" else Path(str(path) + ".gz")
    return gzip.open(gz, "rb")


def rows(path):
    with stream(path) as source:
        yield from map(json.loads, source)


def read(path):
    with stream(path) as source:
        return json.load(source)


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def payload_hash(path):
    with stream(path) as source:
        h = sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def registered_inputs(run, inputs, direct, uniform):
    protocol = read(run / "search/protocol.json")
    require(protocol["acgn_commit"] == COMMIT and protocol["inputs"] == 649 and
            (protocol["seed"], protocol["budget"], protocol["model_prefix"]) == (7493, 32, 8), "Protocol differs")
    for field, path in (("menu_sha256", run / "menus/menus.jsonl"),
                        ("schedule_sha256", INPUTS / "schedules/heldout.jsonl"),
                        ("dataset_sha256", INPUTS / "cohort/dataset/examples.jsonl"),
                        ("generated_sha256", MATCHED / "generated/direct/candidates.jsonl"),
                        ("previous_model_draws_sha256", MATCHED / "scored/direct/draws.jsonl")):
        require(payload_hash(path) == protocol[field], f"Input digest differs: {path}")
    report = read(MATCHED / "generated/direct/report.json")
    require(report["parent_adapter_sha256"] == protocol["adapter_sha256"] ==
            read(MATCHED / "training/direct/report.json")["adapter_sha256"], "Direct model lineage differs")
    for g in rows(MATCHED / "generated/direct/candidates.jsonl"):
        key = g["input_key"]
        require(g["id"] == inputs[key]["id"] and g["seed"] == inputs[key]["sampling_seed"] and
                g["candidates"] == [v["candidate"] for v in direct[key]], "Model samples differ from source")
    for name, groups in (("direct", direct), ("uniform", uniform)):
        summary = read(MATCHED / "scored" / name / "summary.json")
        require(payload_hash(MATCHED / "scored" / name / "draws.jsonl") == summary["draws_sha256"]
                and sum(v["discovery"] for ds in groups.values() for v in ds) == summary["discoveries"],
                f"Archive differs for {name}")


def indexed(data, column):
    result = {}
    for row in data:
        key = row[column]
        require(key not in result, f"Repeated {column} {key}")
        result[key] = row
    return result


def equivalent(v, scope):
    return (v.get("status") == "BOUNDED_EQUIVALENT" and v.get("solver") == "sat4j"
            and v.get("scope") == scope and v.get("bitwidth") == (3 if scope == 3 else 4)
            and v.get("maxseq") == scope and v.get("positive_sat") is True
            and v.get("negative_sat") is True and v.get("counterexample") is False)


def outside(v):
    left, right = v.get("source_canonical"), v.get("candidate_canonical")
    return (v.get("canonical_equal") is False and v.get("command_rules") == []
            and isinstance(left, str) and isinstance(right, str)
            and len(left) == len(right) == 64 and left != right)


def eligible_at_three(case, ref):
    v = case["scope3"]
    key = case["normalized_candidate"]
    return (key not in (None, ref["source"]) and key not in ref["teachers"]
            and v["typed"] is True and v["accepted"] is True and v.get("rewarder_score") == 1
            and v.get("correctness_reward") == 1 and equivalent(v, 3)
            and v["source_ast_sha256"] != v["candidate_ast_sha256"]
            and (outside(v) or v.get("canonical_status") == "CANONICAL_ERROR"))


def decision(case, ref):
    checks = case["scopes4_5"]
    if not eligible_at_three(case, ref):
        require(checks is None, "Unexpected larger-scope checks")
        return "rejected"
    require([c["scope"] for c in checks] == [4, 5], "Missing larger-scope checks")
    for scope, check in zip((4, 5), checks):
        require(check["status"] not in {"ERROR", "TIMEOUT"}, "Incomplete larger-scope check")
        if not equivalent(check, scope):
            return "rejected"
    if case["unresolved"] or case["scope3"].get("canonical_status") == "CANONICAL_ERROR":
        return "unresolved"
    return "verified"


def expected_seed(key, slot, parent):
    h = sha256(f"7493:pivot-search32-v1:{key}:{slot}:{parent}".encode()).digest()
    return int.from_bytes(h[:8], "little") % 2**63


def subset_count(pairs, keys):
    included = [(key, dest) for key, dest in pairs if key in keys]
    return {"discoveries": len(included), "inputs_with_discovery": len({k for k, _ in included})}


def normalized_menu(options, context, source, norm, strict):
    keys, unresolved = {}, []
    for text in options:
        try:
            n = norm.normalize(context, text)
        except RuntimeError:
            v = strict.score(context, source, text)
            require(v["typed"] is False and v["status"] in {"INVALID_PREDICATE", "TYPE_ERROR"}, v)
            keys[text] = None
            continue
        keys[text] = n["normalized_sha256"]
        if n.get("unresolved_obligations"):
            unresolved.append(text)
    return {"options": options, "keys": keys, "unresolved_menu": unresolved}


def make_native(run, output, inputs, ledgers, menus):
    from rl.equality_explorer import transfer_check
    from rl.equality_explorer.data import alpha_key
    from rl.equality_explorer.exclusion_mutation import mutation_menu
    from rl.equality_explorer.proposals import proposal_candidates
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    from rl.equality_explorer.score_exclusion import checked_native
    from rl.equality_explorer.verifier import Verifier
    from rl.equality_explorer.verifier_build import verify_build

    build, release = ROOT / "build", ROOT / ".deps/acgn-v3.6"
    classes = build / "verifier/classes"
    receipt = verify_build(classes, build / "normalizer", release)
    require(receipt["build"]["acgn"]["commit"] == COMMIT, "Frozen CanDis build changed")
    teachers = defaultdict(set)
    for row in rows(INPUTS / "cohort/dataset/examples.jsonl"):
        if row["split"] == "test":
            teachers[sha256(alpha_key(row["context"] + " " + row["source"]).encode()).hexdigest()].add(row["target"])
    refs, menu_hashes = {}, defaultdict(dict)
    raw_extra = indexed(rows(run / "menus/raw-extra-options.jsonl"), "input_key")
    raw_hashes = {}
    case_count = 0
    with ExitStack() as stack:
        norm = stack.enter_context(RewriteNormalizer(build / "normalizer", release))
        strict = stack.enter_context(Verifier(classes, release, timeout=60))
        staging = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="pivot-audit-classes-")))
        wider = transfer_check.Worker(transfer_check.build(staging, release), 60)
        stack.callback(wider.close)
        raw_out = stack.enter_context((output / "native.jsonl.gz").open("wb"))
        proof = stack.enter_context(gzip.GzipFile(filename="", fileobj=raw_out, mode="wb", mtime=0))
        for key, row in inputs.items():
            context, source = row["context"], row["source"]
            src = norm.normalize(context, source)
            exclusions = [norm.normalize(context, t) for t in sorted(teachers[key])]
            require(exclusions and all(not n.get("unresolved_obligations") for n in [src, *exclusions]), key)
            ref = refs[key] = {"source": src["normalized_sha256"], "source_ast": src["ast_sha256"],
                              "teachers": sorted({n["normalized_sha256"] for n in exclusions})}
            for parent, (text, m) in menus[key].items():
                require(norm.normalize(context, text)["normalized_sha256"] == parent, (key, parent))
                generated = normalized_menu(mutation_menu(context, text), context, text, norm, strict)
                require(generated == m, f"Menu differs from fresh enumeration {key} {parent}")
                menu_hashes[key][parent] = sha256(canonical(generated)).hexdigest()
            offered = set(menus[key][ref["source"]][1]["options"])
            extra = [t for t in proposal_candidates(source, limit=sys.maxsize) if t not in offered]
            verified_extra = normalized_menu(extra, context, source, norm, strict)
            claimed = raw_extra.get(key, {"keys": {}, "unresolved": []})
            require(verified_extra["keys"] == claimed["keys"] and verified_extra["unresolved_menu"] == claimed["unresolved"],
                    f"Unrestricted proposal support differs at {key}")
            raw_hashes[key] = sha256(canonical([claimed["keys"], claimed["unresolved"]])).hexdigest()
            texts = sorted({d["candidate"] for arm in ledgers.values() for d in arm[key]})
            for text in texts:
                v = checked_native(strict, row, text, build / "semantic/classes")
                require(v["status"] not in {"WORKER_ERROR", "TIMEOUT", "SOLVER_ERROR", "CANONICAL_ERROR",
                                            "MODULE_ERROR", "INVALID_SOURCE", "REWARDER_ERROR", "ERROR"}, v)
                key_out, pending = None, []
                if v["typed"]:
                    n = norm.normalize(context, text)
                    require(n["ast_sha256"] == v["candidate_ast_sha256"] and ref["source_ast"] == v["source_ast_sha256"],
                            f"Parser differs from normalizer for {key} {text}")
                    key_out, pending = n["normalized_sha256"], n.get("unresolved_obligations", [])
                case = dict(input_key=key, candidate=text, normalized_candidate=key_out, unresolved=pending,
                            scope3=v, scopes4_5=None)
                if eligible_at_three(case, ref):
                    case["scopes4_5"] = wider.check({**row, "candidate": text})["checks"]
                decision(case, ref)
                proof.write(canonical(case) + b"\n")
                case_count += 1
    write(output / "raw-extra-hashes.json", raw_hashes)
    write(output / "references.json", refs)
    write(output / "menu-hashes.json", menu_hashes)
    print(f"Fresh JVMs checked {case_count} distinct input/surface combinations", file=sys.stderr, flush=True)


def all_menus(run, inputs):
    result = defaultdict(dict)
    original = list(rows(run / "menus/menus.jsonl"))
    require([d["input_key"] for d in original] == list(inputs), "Original menu order or cohort differs")
    refs = read(run / "search/references.json")
    for m in original:
        key = m["input_key"]
        parent = refs[key]["source"]
        result[key][parent] = inputs[key]["source"], {"options": m["uniform32"], "keys": m["keys"],
                                                       "unresolved_menu": m["unresolved_menu"]}
    for m in rows(run / "search/pivot-menus.jsonl"):
        key, parent = m["input_key"], m["parent_key"]
        require(parent not in result[key], f"Duplicate root or pivot {key} {parent}")
        result[key][parent] = m["parent_candidate"], {k: m[k] for k in ("options", "keys", "unresolved_menu")}
    return result


def load_ledger(path, inputs, budget):
    groups = defaultdict(list)
    for row in rows(path):
        key = row["input_key"]
        require(row["id"] == inputs[key]["id"] and row["ordinal"] == 1 + len(groups[key]), "Wrong input/slot")
        groups[key].append(row)
    require(set(groups) == set(inputs) and all(len(g) == budget for g in groups.values()), "Wrong draw budget")
    return groups


def direct_membership(run, direct, uniform, roots):
    annotated = {(r["input_key"], r["normalized_candidate"]): r for r in rows(run / "menus/membership.jsonl")}
    require(len(annotated) == 62, "Incomplete annotated direct set")
    uniform8 = {(k, v["normalized_candidate"]) for k, group in uniform.items() for v in group if v["discovery"]}
    direct_only = Counter()
    for key, group in direct.items():
        for d in group:
            if not d["discovery"]:
                continue
            pair = key, d["normalized_candidate"]
            m = roots[key]
            witness = [t for t in m["options"] if m["keys"][t] == pair[1]]
            outcome = "inside" if witness else "unresolved" if m["unresolved_menu"] else "outside"
            a = annotated.pop(pair)
            require(a["uniform8_shared"] == (pair in uniform8) and a["membership"] == outcome and
                    set(a["menu_witnesses"]) == set(witness) and a["first_draw"] == d["ordinal"], a)
            if pair not in uniform8:
                direct_only[outcome] += 1
    require(not annotated and sum(direct_only.values()) == 58, "Incorrect direct-only cohort")
    return direct_only


def pick_parent(arm, root, menus, found, pivots, cursor):
    """Inspect previously verified pivots only. The original-root menu is the fallback."""
    if arm == "hybrid":
        for step in range(len(pivots)):
            index = (cursor + step) % len(pivots)
            parent = pivots[index]
            offered = [t for t in menus[parent][1]["options"] if menus[parent][1]["keys"][t] not in found]
            if offered:
                return parent, offered, (index + 1) % len(pivots)
    return root, [t for t in menus[root][1]["options"] if menus[root][1]["keys"][t] not in found], cursor


def audit(run, evidence, inputs, ledgers, menus):
    refs = read(evidence / "references.json")
    hashes = read(evidence / "menu-hashes.json")
    require(read(run / "search/references.json") == refs, "Native source/teacher sets differ")
    require(set(refs) == set(hashes) == set(inputs), "Incomplete fresh reference evidence")
    cases = {}
    for d in rows(evidence / "native.jsonl"):
        pair = d["input_key"], d["candidate"]
        require(pair not in cases, "Duplicate native case")
        cases[pair] = d
    sampled = {(k, d["candidate"]) for groups in ledgers.values() for k, ds in groups.items() for d in ds}
    require(sampled == set(cases), "Native cases differ from distinct proposals")
    roots = {}
    for k, m in menus.items():
        root = refs[k]["source"]
        require(root in m and m[root][0] == inputs[k]["source"] and
                {p: sha256(canonical(data)).hexdigest() for p, (_, data) in m.items()} == hashes[k], "Menu evidence differs")
        roots[k] = m[root][1]
    direct = load_ledger(MATCHED / "scored/direct/draws.jsonl", inputs, 8)
    uniform8 = load_ledger(MATCHED / "scored/uniform/draws.jsonl", inputs, 8)
    registered_inputs(run, inputs, direct, uniform8)
    labels = direct_membership(run, direct, uniform8, roots)
    rawextra = indexed(rows(run / "menus/raw-extra-options.jsonl"), "input_key")
    extra_hashes = read(evidence / "raw-extra-hashes.json")
    for k in inputs:
        extra = rawextra.get(k, {"keys": {}, "unresolved": []})
        require(sha256(canonical([extra["keys"], extra["unresolved"]])).hexdigest() == extra_hashes[k], "Raw extras differ")
    annotations = list(rows(run / "menus/membership.jsonl"))
    for d in annotations:
        k = d["input_key"]
        extra = rawextra.get(k, {"keys": {}, "unresolved": []})
        combined = {**roots[k]["keys"], **extra["keys"]}
        witnesses = {t for t, v in combined.items() if v == d["normalized_candidate"]}
        outcome = "inside" if witnesses else "unresolved" if extra["unresolved"] or roots[k]["unresolved_menu"] else "outside"
        require(d["raw_membership"] == outcome and set(d["raw_menu_witnesses"]) == witnesses, d)
    raw_descendants = set()
    all_finds, noops = defaultdict(set), defaultdict(set)
    proposals, stages = defaultdict(Counter), defaultdict(Counter)
    descendants, outside_desc, parent_stats, unknown = set(), set(), {}, set()
    pivot_input_keys = set()
    prefix_pairs = set()
    for k in inputs:
        root = refs[k]["source"]
        root_keys = {roots[k]["keys"][t] for t in roots[k]["options"]}
        for arm in ARMS:
            found, seen_typed, pivots, parent_slot = set(), set(), [], {}
            cursor = 0
            for row in ledgers[arm][k]:
                slot, text, stage = row["ordinal"], row["candidate"], row["stage"]
                dst_key = row["normalized_candidate"]
                if arm != "uniform" and slot <= 8:
                    frozen = direct[k][slot-1]
                    require(stage == "model" and all(row[v] == frozen[v] for v in
                            ("input_key", "candidate", "ordinal", "normalized_candidate", "discovery")),
                            f"Model draw differs: {arm} {k} {slot}")
                else:
                    parent, available, cursor = pick_parent(arm, root, menus[k], found, pivots, cursor)
                    expected_stage = "pivot" if parent != root else "root" if available else "empty_identity"
                    seed = expected_seed(k, slot, parent)
                    choice = random.Random(seed).choice(available) if available else inputs[k]["source"]
                    require((stage, row["parent_key"], row["seed"], text, row["eligible_before_draw"], row["parent_slot"])
                            == (expected_stage, parent, seed, choice, len(available), parent_slot.get(parent, 0)),
                            f"Seeded proposal differed at {arm} {k} #{slot}")
                    if stage == "empty_identity":
                        noops[arm].add(k)
                    if stage == "pivot":
                        parent_stats[k, parent]["draws"] += 1
                case = cases[k, text]
                require(dst_key == case["normalized_candidate"] and row["typed"] == case["scope3"]["typed"], (k, slot, text))
                outcome = decision(case, refs[k])
                pair = k, dst_key
                is_new = outcome == "verified" and dst_key not in found
                require(is_new == row["discovery"], f"Fresh discovery mismatch at {arm} {k} #{slot}")
                if outcome == "unresolved":
                    unknown.add(pair)
                stages[arm][stage] += 1
                require(row["outside_root_menu"] == (dst_key is not None and dst_key not in root_keys and not roots[k]["unresolved_menu"]), "Full menu flag differs")
                require(row["arm"] == arm, "Arm label differs")
                if stage == "model":
                    require(row["seed"] == inputs[k]["sampling_seed"] and row["parent_key"] == root and row["parent_slot"] == 0, "Model prefix provenance differs")
                v = row["verification"]
                if v is not None:
                    fields = ("status", "accepted", "typed", "scope", "positive_sat", "negative_sat", "counterexample",
                              "rewarder_score", "source_ast_sha256", "candidate_ast_sha256", "canonical_equal",
                              "source_canonical", "candidate_canonical", "canonical_status", "command_rules")
                    require(all(case["scope3"].get(f) == v.get(f) for f in fields), f"Native verdict differs for {k} {text!r}")
                if row["typed"]:
                    proposals[arm]["typed"] += 1
                    proposals[arm]["typed_repeats"] += dst_key in seen_typed
                    seen_typed.add(dst_key)
                if is_new:
                    found.add(dst_key)
                    all_finds[arm].add(pair)
                    if stage == "model":
                        prefix_pairs.add(pair)
                        if not roots[k]["unresolved_menu"] and dst_key not in root_keys:
                            pivots.append(dst_key)
                            parent_slot[dst_key] = slot
                            pivot_input_keys.add(k)
                            if arm == "hybrid":
                                require(menus[k][dst_key][0] == text, "Pivot surface differs from discovery")
                                parent_stats[pair] = dict(input_key=k, parent_key=dst_key, parent_candidate=text,
                                                          first_model_slot=slot, draws=0, discoveries=0, outside_root=0)
                    if stage == "pivot":
                        descendants.add(pair)
                        parent_stats[k, row["parent_key"]]["discoveries"] += 1
                        if dst_key not in root_keys and not roots[k]["unresolved_menu"]:
                            outside_desc.add(pair)
                            extra = rawextra.get(k, {"keys": {}, "unresolved": []})
                            if dst_key not in extra["keys"].values() and not extra["unresolved"]:
                                raw_descendants.add(pair)
                            parent_stats[k, row["parent_key"]]["outside_root"] += 1
            require(len(found) == sum(v["discovery"] for v in ledgers[arm][k]), "Discovery double count")
            if arm == "hybrid":
                require(set(menus[k]) == {root, *pivots}, "Menu exists for an unobserved pivot or is missing")
    all_keys = set(inputs)
    common_actions = all_keys - set().union(*noops.values())
    paired = {}
    for arm in ARMS:
        paired[arm] = dict(draws=sum(stages[arm].values()), stages=stages[arm], **proposals[arm],
                           **subset_count(all_finds[arm], all_keys),
                           common_nonidentity=subset_count(all_finds[arm], common_actions),
                           pivot_inputs=subset_count(all_finds[arm], pivot_input_keys))
    reported = read(run / "search/comparison.json")
    for arm, a in paired.items():
        official = reported["arms"][arm]
        require(all(official[field] == a[field] for field in ("draws", "typed", "typed_repeats", "discoveries"))
                and official["discovery_inputs"] == a["inputs_with_discovery"]
                and official["common_full_draw_inputs"] == len(common_actions)
                and official["common_full_draw_discoveries"] == a["common_nonidentity"]["discoveries"]
                and official["common_full_draw_hits"] == a["common_nonidentity"]["inputs_with_discovery"],
                f"Reported counts differ for {arm}")
    require(len(prefix_pairs) == 62, "Frozen first-eight discovery set changed")
    require(len(parent_stats) == labels["outside"], "Outside targets differ from causal pivot set")
    # Each pair in a descendant set is distinct for its original input.
    return dict(complete=True, acgn_commit=COMMIT, inputs=len(inputs), slots_per_input=32,
                direct_only_full_menu=labels, eligible_pivots=len(parent_stats), pivot_inputs=len(pivot_input_keys),
                source_menu_sizes=[min(len(m["options"]) for m in roots.values()),
                                   max(len(m["options"]) for m in roots.values())],
                actionable_32_common_inputs=len(common_actions), native_unique_surfaces=len(cases),
                unresolved_uncredited_pairs=sorted(unknown-set().union(*all_finds.values())), arms=paired,
                distinct_descendants=len(descendants), descendant_inputs=len({k for k,d in descendants}),
                outside_original_menu_descendants=len(outside_desc), outside_unrestricted_proposal_menu_descendants=len(raw_descendants),
                descendants_found_by_uniform32=len(descendants & all_finds["uniform"]),
                descendants_found_by_always_root=len(descendants & all_finds["always_root"]),
                discoveries_shared_with_uniform32=len(all_finds["hybrid"] & all_finds["uniform"]),
                discoveries_shared_with_always_root=len(all_finds["hybrid"] & all_finds["always_root"])), list(parent_stats.values())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True, help="bundle/run root with menus/ and search/")
    cli.add_argument("--output", type=Path, help="new directory for fresh JVM audit, defaults to RUN/audit")
    cli.add_argument("--offline", action="store_true", help="verify and recount RUN/audit with the standard library")
    a = cli.parse_args()
    run = a.run.resolve()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    require(len(inputs) == 649, "Incorrect cohort")
    ledgers = {arm: load_ledger(run / "search" / arm / "draws.jsonl", inputs, 32) for arm in ARMS}
    menus = all_menus(run, inputs)
    if a.offline:
        evidence = run / "audit"
        sealed = read(evidence / "receipt.json")
        for name, value in sealed["audit_files"].items():
            require(file_hash(evidence / name) == value, f"Archived evidence changed: {name}")
    else:
        evidence = a.output or run / "audit"
        evidence.mkdir(parents=True, exist_ok=True)
        require(not any(evidence.iterdir()), f"Use a fresh directory for native replay: {evidence}")
        make_native(run, evidence, inputs, ledgers, menus)
    result, pivot_stats = audit(run, evidence, inputs, ledgers, menus)
    if a.offline:
        require(result == sealed["result"], "Archived result differs from fresh recount")
        require(pivot_stats == list(rows(evidence / "per-pivot.jsonl")), "Per-pivot recount differs")
    else:
        (evidence / "per-pivot.jsonl").write_bytes(b"".join(canonical(v) + b"\n" for v in pivot_stats))
        files = {f.name: file_hash(f) for f in evidence.iterdir() if f.is_file()}
        write(evidence / "receipt.json", dict(result=result, audit_files=files))
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
