"""Compare bounded, off-CanDis held-out rewrites by their normalized per-input keys."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

from .teacher_excluded_eval import ARMS, digest, read, rows, save


def references(run):
    folder = run / "normalizer"
    path = folder / "test.jsonl"
    report = read(folder / "test-report.json")
    if not report["complete"] or digest(path) != report["catalog_sha256"]:
        raise ValueError("Incomplete normalized test catalog")
    refs = {}
    ids = set()
    for item in rows(path):
        if item["split"] != "test" or item["id"] in ids:
            raise ValueError("Unexpected teacher split or repeated row")
        ids.add(item["id"])
        source = item["normalized_source_sha256"]
        inp = item["input_key"]
        ref = refs.setdefault(inp, dict(source=source, source_ast=item["source_ast_sha256"],
                                        teachers=defaultdict(list), raw_teachers=set()))
        if (source, item["source_ast_sha256"]) != (ref["source"], ref["source_ast"]):
            raise ValueError("Normalized catalog mixes different sources for one input")
        ref["teachers"][item["normalized_candidate_sha256"]].append(item["id"])
        ref["raw_teachers"].add(item["candidate_ast_sha256"])
    if len(refs) != 649 or len(ids) != 695:
        raise ValueError("Incomplete held-out teacher references")
    return refs


def service(run, release):
    # Use the same frozen client and receipt as the train-time novelty gate.
    sys.path.insert(0, str(run / "source"))
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    return RewriteNormalizer(run / "normalizer", release)


def checked_key(norm, context, formula, expected_ast):
    result = norm.normalize(context, formula)
    if result["ast_sha256"] != expected_ast:
        raise ValueError(f"Normalizer and strict verifier disagree on {formula}")
    key = result["normalized_sha256"]
    if not isinstance(key, str) or len(key) != 64:
        raise ValueError(f"No normalized identity for {formula}")
    return key


def normalized_menu(run, release):
    folder = run / "audit"
    texts = folder / "menu-candidates.jsonl"
    raw_path = folder / "uniform-menu.jsonl"
    if digest(raw_path) != "a42e851e4a5d431cda93a915b5fdbe30a92db803a870519f6d42bdd415b5799e":
        raise ValueError("Raw full-menu identity changed")
    original = {row["input_key"]:row["shapes"] for row in rows(raw_path)}
    output = folder / "normalized-menu.jsonl"
    temporary = folder / "normalized-menu.tmp"
    count = 0
    keys = set()
    with service(run, release) as norm, temporary.open("w") as stream:
        for row in rows(texts):
            inp = row["input_key"]
            expected = original.pop(inp)
            if [v["ast_sha256"] for v in row["entries"]] != expected:
                raise ValueError("Rebuilt edit menu differs from frozen inventory")
            normalized = []
            for entry in row["entries"]:
                key = checked_key(norm, row["context"], entry["candidate"], entry["ast_sha256"])
                keys.add((inp, key))
                normalized.append(key)
            count += len(normalized)
            print(json.dumps(dict(input_key=inp, normalized_keys=normalized)), file=stream)
    if original or count != 5386:
        raise ValueError("Incomplete normalized menu census")
    temporary.replace(output)
    save(folder / "normalized-menu-report.json", dict(complete=True, inputs=649, options=count,
         normalized_pairs=len(keys), raw_menu_sha256=digest(raw_path), texts_sha256=digest(texts),
         normalizer_build_sha256=digest(run/"normalizer/build.json"), normalized_menu_sha256=digest(output)))


def slice_stats(cases, all_accepted):
    counts = Counter()
    groups = {}
    raw = {}
    for pair, row in cases.items():
        counts[row["decision"]] += 1
        counts["off_candis_draws"] += len(row["draws"])
        counts["raw_nonteacher_pairs"] += int(not row["raw_teacher_match"])
        if row["decision"] != "retained":
            continue
        key = (row["input_key"], row["normalized_candidate_sha256"])
        members = groups.setdefault(key, [])
        members.append(row)
        raw[pair] = row
    outside_menu = 0
    prefixes = Counter()
    for members in groups.values():
        support = {r["in_normalized_menu"] for r in members}
        if len(support) != 1:
            raise ValueError("Full-menu membership depends on spelling of the same normalized AST")
        outside_menu += int(not support.pop())
        first = min(d["ordinal"] for r in members for d in r["draws"])
        for k in (1,2,4,8):
            prefixes[k] += int(first<=k)
    return dict(raw_accepted_distinct_pairs=all_accepted, raw_off_candis_pairs=len(cases),
                raw_off_candis_draws=counts["off_candis_draws"], raw_nonteacher_distinct_pairs=counts["raw_nonteacher_pairs"],
                raw_pairs_matching_normalized_input=counts["input_match"],
                raw_pairs_matching_normalized_teacher_after_input=counts["teacher_match"],
                raw_pairs_retained_before_normalized_dedup=len(raw),
                normalized_duplicates_collapsed=len(raw)-len(groups), distinct_normalized_pairs=len(groups),
                inputs_with_normalized_discovery=len({i for i,k in groups}), outside_full_normalized_menu=outside_menu,
                distinct_at_draw_prefix={k:prefixes[k] for k in (1,2,4,8)})


def score(run, arm, release):
    folder = run / "audit" / arm
    original = folder / "results.jsonl"
    summary = read(folder / "summary.json")
    cached = folder / "uncached-scopes.jsonl"
    uncached = read(folder / "uncached-scopes-report.json")
    menu_report = read(run / "audit/normalized-menu-report.json")
    menu_path = run / "audit/normalized-menu.jsonl"
    build_sha = digest(run / "normalizer/build.json")
    if (not summary["complete"] or not uncached["complete"] or not menu_report["complete"]
            or digest(original) != summary["artifact_sha256"]["results.jsonl"]
            or digest(original) != uncached["larger_scope_ledger_sha256"] or digest(cached) != uncached["uncached_ledger_sha256"]
            or digest(menu_path) != menu_report["normalized_menu_sha256"] or build_sha != menu_report["normalizer_build_sha256"]):
        raise ValueError("Incomplete wider-scope or normalized menu evidence")
    menu = {r["input_key"]:set(r["normalized_keys"]) for r in rows(menu_path)}
    refs = references(run)
    if set(menu)!=set(refs):
        raise ValueError("Mismatched held-out inputs")
    native = {r["id"]:r["checks"] for r in rows(cached)}
    cases = {}
    with service(run, release) as norm:
        for row in rows(original):
            if not row["unrecognized"]:
                continue
            checks = native.pop(row["id"])
            if checks != row["checks"]:
                raise ValueError("Fresh and original transfer results disagree")
            if not row["all_bounds"]:
                continue
            evidence = row["evidence"]
            if (evidence["canonical_equal"] is not False or evidence["command_rules"] != []
                    or evidence["source_canonical"] == evidence["candidate_canonical"]
                    or [c["scope"] for c in checks] != [4,5] or not all(c["bitwidth"]==4 and
                    c["status"]=="BOUNDED_EQUIVALENT" and c["solver"]=="sat4j" and c["counterexample"] is False and
                    c["positive_sat"] and c["negative_sat"] for c in checks)):
                raise ValueError("Missing outside-CanDis evidence")
            candidate_ast = evidence["candidate_ast_sha256"]
            key = checked_key(norm, row["context"], row["candidate"], candidate_ast)
            source_key = checked_key(norm, row["context"], row["source"], evidence["source_ast_sha256"])
            for draw in row["draws"]:
                inp = draw["input"]
                ref = refs[inp]
                if (source_key, evidence["source_ast_sha256"]) != (ref["source"], ref["source_ast"]):
                    raise ValueError("Source did not match normalized teacher catalog")
                teachers = sorted(ref["teachers"].get(key, []))
                decision = "input_match" if source_key == key else "teacher_match" if teachers else "retained"
                pair = inp, candidate_ast
                case = cases.setdefault(pair, dict(arm=arm, input_key=inp, row_id=draw["row"], group=draw["group"],
                    origin=draw["origin"], context=row["context"], source=row["source"], candidate=row["candidate"],
                    candidate_ast_sha256=candidate_ast, normalized_candidate_sha256=key, normalized_source_sha256=source_key,
                    raw_teacher_match=candidate_ast in ref["raw_teachers"], matching_normalized_teacher_ids=teachers,
                    decision=decision, in_normalized_menu=key in menu[inp], evidence=evidence, scope4_5=checks, draws=[]))
                if case["normalized_candidate_sha256"] != key or case["normalized_source_sha256"] != source_key:
                    raise ValueError("Same resolved AST received inconsistent normalization")
                if arm=="uniform" and not case["in_normalized_menu"]:
                    raise ValueError("Uniform proposal outside normalized finite edit menu")
                case["draws"].append(dict(ordinal=draw["ordinal"], truncated=draw["truncated"], audit_result_id=row["id"]))
    if native:
        raise ValueError("Unmatched fresh native replay records")
    ledger = folder / "normalized-cases.jsonl"
    with ledger.open("x") as stream:
        for _, row in sorted(cases.items()):
            row["draws"].sort(key=lambda d:d["ordinal"])
            print(json.dumps(row, sort_keys=True), file=stream)
    stats = {}
    for origin in ("all","alloy4fun","synthetic"):
        subset = {k:r for k,r in cases.items() if origin=="all" or r["origin"]==origin}
        wider = summary["stats"][origin]["all_bounds"]
        stats[origin] = slice_stats(subset,wider["directed_input_candidate_asts"])
    save(folder/"normalized-report.json", dict(complete=True, arm=arm, stats=stats, cases_sha256=digest(ledger),
        audit_summary_sha256=digest(folder/"summary.json"), fresh_scopes_sha256=digest(cached),
        test_teachers_sha256=digest(run/"normalizer/test.jsonl"), normalized_menu_sha256=digest(menu_path),
        normalizer_build_sha256=build_sha, protocol_sha256=digest(run/"protocol.json")))


def comparison(run):
    audit = run/"audit"
    reports = {}
    discoveries = {}
    manifests = set()
    paths = {}
    for arm in ARMS:
        folder = audit/arm
        report = read(folder/"normalized-report.json")
        ledger = folder/"normalized-cases.jsonl"
        if not report["complete"] or report["cases_sha256"] != digest(ledger):
            raise ValueError("Incomplete normalized scoring")
        manifests.add(tuple(report[k] for k in ("protocol_sha256","normalized_menu_sha256","test_teachers_sha256","normalizer_build_sha256")))
        paths[arm] = digest(folder/"normalized-report.json")
        cases = defaultdict(list)
        for r in rows(ledger):
            if r["decision"]=="retained":
                cases[r["input_key"],r["normalized_candidate_sha256"]].append(r)
        if len(cases) != report["stats"]["all"]["distinct_normalized_pairs"]:
            raise ValueError("Normalized count mismatch")
        discoveries[arm] = cases
        reports[arm] = report["stats"]
    if len(manifests)!=1:
        raise ValueError("Arms used different normalization or references")
    catalog = audit/"model-discoveries.jsonl"
    with catalog.open("x") as stream:
        for k, cases in sorted(discoveries["after"].items()):
            rep = min(cases,key=lambda r:min(d["ordinal"] for d in r["draws"]))
            print(json.dumps(dict(**rep,also_found_by=[a for a in ("control","uniform") if k in discoveries[a]],
                raw_representative_ast_sha256=sorted(r["candidate_ast_sha256"] for r in cases)),sort_keys=True),file=stream)
    overlap = {}
    for a,b in combinations(ARMS,2):
        left,right=discoveries[a].keys(),discoveries[b].keys()
        overlap[f"{a}_vs_{b}"] = dict(shared=len(left&right),left_only=len(left-right),right_only=len(right-left))
    save(audit/"comparison.json",dict(complete=True,arms=reports,overlap_primary=overlap,
        equal_proposals_per_arm=5192,arm_reports_sha256=paths,model_catalog_sha256=digest(catalog)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--source-root",type=Path)
    parser.add_argument("action",choices=("menu","score","compare"))
    parser.add_argument("--arm",choices=ARMS)
    args=parser.parse_args()
    run=args.run.resolve()
    if args.action=="menu": normalized_menu(run,args.source_root)
    elif args.action=="score": score(run,args.arm,args.source_root)
    else: comparison(run)


if __name__=="__main__":
    main()
