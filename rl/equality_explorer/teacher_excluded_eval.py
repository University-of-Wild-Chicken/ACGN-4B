"""Score completed held-out runs against all known answers for each masked input."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path


ARMS = ("after", "control", "uniform")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def digest(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def primary(item):
    return not item["matching_teacher_ids"]


def stats(items):
    items = list(items)
    return {
        "distinct_pairs": len(items),
        "distinct_inputs": len({item["input_key"] for item in items}),
        "charged_draws_with_hit": sum(len(item["draws"]) for item in items),
        "outside_menu": sum(not item["in_uniform_menu"] for item in items),
        "pairs_with_eos_or_menu_draw": sum(any(not d["truncated"] for d in item["draws"]) for item in items),
        "without_one_operand_padding": sum(not item["one_operand_padding"] for item in items),
        "unordered_in_alpha_context": len({tuple(item["unordered_alpha_pair"]) for item in items}),
    }


def catalogs(run, dataset_sha):
    teachers_dir = run / "teachers"
    teacher_file = teachers_dir / "test.jsonl"
    teacher_report = read(teachers_dir / "test-report.json")
    expected = teacher_report["catalog_sha256"]
    if (teacher_report["complete"] is not True or teacher_report["split"] != "test"
            or teacher_report["data_sha256"] != dataset_sha or digest(teacher_file) != expected):
        raise ValueError("Test teacher catalog does not match its completed report")
    teachers = defaultdict(lambda: defaultdict(list))
    ids = set()
    for teacher in rows(teacher_file):
        row = teacher["id"]
        if teacher["split"] != "test" or row in ids:
            raise ValueError("Unexpected split or duplicate teacher row")
        ids.add(row)
        teachers[teacher["input_key"]][teacher["candidate_ast_sha256"]].append(row)
    if len(teachers) != 649 or len(ids) != 695:
        raise ValueError("Incomplete pinned test teacher catalog")

    menu_file = run / "audit" / "uniform-menu.jsonl"
    menu = {item["input_key"]: set(item["shapes"]) - {None} for item in rows(menu_file)}
    if digest(menu_file) != "a42e851e4a5d431cda93a915b5fdbe30a92db803a870519f6d42bdd415b5799e" or set(menu) != set(teachers):
        raise ValueError("Finite edit menu inventory does not match the pinned test cohort")
    return teachers, menu


def evaluate_arm(run, arm):
    out = run / "audit" / arm
    summary = read(out / "summary.json")
    ev = run / "eval" / arm
    report = read(ev / "report.json")
    if (not summary["complete"] or not report["complete"] or summary["arm"] != arm
            or report["arm"] != arm or summary["eval_report_sha256"] != digest(ev / "report.json")
            or summary["artifact_sha256"]["results.jsonl"] != digest(out / "results.jsonl")
            or report["ledger_sha256"] != digest(ev / "rollouts.jsonl")):
        raise ValueError("Unbound larger-scope results or evaluation")
    teachers, menu = catalogs(run, summary["dataset_sha256"])
    cases = {}
    for result in rows(out / "results.jsonl"):
        if not result["all_bounds"] or not result["unrecognized"]:
            continue
        evidence = result["evidence"]
        shape = result["shape"]
        if (evidence["source_canonical"] == evidence["candidate_canonical"]
                or evidence["canonical_equal"] is not False or evidence["command_rules"] != []
                or [(c["scope"],c["bitwidth"]) for c in result["checks"]] != [(4,4),(5,4)]
                or not all(c["solver"] == "sat4j" and c["status"] == "BOUNDED_EQUIVALENT" and
                           c["counterexample"] is False and c["positive_sat"] is True and c["negative_sat"] is True
                           for c in result["checks"])):
            raise ValueError("Missing CanDis or cross-scope discovery evidence")
        unordered = [result["alpha_context_sha256"], *sorted((shape["alpha_source_ast"],shape["alpha_candidate_ast"]))]
        candidate = evidence["candidate_ast_sha256"]
        for draw in result["draws"]:
            inp = draw["input"]
            if inp not in teachers:
                raise ValueError(f"Unknown test input {inp}")
            key = (inp, candidate)
            if key not in cases:
                cases[key] = dict(input_key=inp, candidate_ast_sha256=candidate, arm=arm, origin=draw["origin"],
                                  row_id=draw["row"], group=draw["group"], context=result["context"],
                                  source=result["source"], candidate=result["candidate"], evidence=evidence,
                                  scope4_5=result["checks"], in_uniform_menu=candidate in menu[inp],
                                  matching_teacher_ids=sorted(teachers[inp].get(candidate, [])),
                                  unordered_alpha_pair=unordered, one_operand_padding=shape["top_level_identity_extension"],
                                  draws=[])
            case = cases[key]
            if any((case["row_id"] != draw["row"], case["origin"] != draw["origin"],
                    case["unordered_alpha_pair"] != unordered, case["one_operand_padding"] != shape["top_level_identity_extension"])):
                raise ValueError("Inconsistent properties of one input and candidate AST")
            case["draws"].append(dict(ordinal=draw["ordinal"], truncated=draw["truncated"], audit_result_id=result["id"]))
    raw_count = summary["stats"]["all"]["all_bounds_unrecognized"]["directed_input_candidate_asts"]
    if len(cases) != raw_count:
        raise ValueError("Outside-CanDis counts differ from wider scope audit")
    if arm == "uniform" and any(not c["in_uniform_menu"] for c in cases.values()):
        raise ValueError("Uniform draw fell outside its candidate menu")

    ledger = out / "off-candis.jsonl"
    with ledger.open("x") as stream:
        for _, item in sorted(cases.items()):
            item["draws"].sort(key=lambda d:d["ordinal"])
            stream.write(json.dumps(item, sort_keys=True) + "\n")
    breakdown = {}
    for origin in ("all", "alloy4fun", "synthetic"):
        group = [c for c in cases.values() if origin == "all" or c["origin"] == origin]
        ref = summary["stats"][origin]["all_bounds"]
        breakdown[origin] = dict(all_accepted_pairs=ref["directed_input_candidate_asts"],
                                 accepted_inputs=ref["input_keys"], outside_CanDis=stats(group),
                                 teacher_matches=stats(c for c in group if not primary(c)),
                                 nonteacher=stats(c for c in group if primary(c)))
    save(out / "teacher-excluded.json", dict(complete=True, arm=arm, stats=breakdown, protocol_sha256=digest(run/"protocol.json"),
         test_teacher_sha256=digest(run/"teachers/test.jsonl"), menu_sha256=digest(run/"audit/uniform-menu.jsonl"),
         audit_report_sha256=digest(out/"summary.json"), cases_sha256=digest(ledger)))


def compare(run):
    summaries, primary_sets, raw_sets = {}, {}, {}
    lineages = set()
    for arm in ARMS:
        root = run / "audit" / arm
        summary = read(root / "teacher-excluded.json")
        ledger = root / "off-candis.jsonl"
        if (not summary["complete"] or summary["cases_sha256"] != digest(ledger)
                or summary["audit_report_sha256"] != digest(root/"summary.json")):
            raise ValueError(f"Incomplete discovery ledger for {arm}")
        summaries[arm] = summary["stats"]
        catalog = {(x["input_key"],x["candidate_ast_sha256"]):x for x in rows(ledger)}
        raw_sets[arm] = set(catalog)
        primary_sets[arm] = {k for k,x in catalog.items() if primary(x)}
        lineages.add((summary["menu_sha256"],summary["protocol_sha256"],summary["test_teacher_sha256"]))
    if len(lineages) != 1:
        raise ValueError("Arms had mismatched scoring references")
    def overlap(sets):
        return {f"{a}_vs_{b}":dict(shared=len(sets[a]&sets[b]), left_only=len(sets[a]-sets[b]),
                                  right_only=len(sets[b]-sets[a])) for a,b in combinations(ARMS,2)}
    bonus_cases = [c for c in rows(run/"audit/after/off-candis.jsonl") if primary(c)]
    with (run/"audit/model-discoveries.jsonl").open("x") as stream:
        for case in bonus_cases:
            key = (case["input_key"],case["candidate_ast_sha256"])
            case["also_found_by"] = [a for a in ARMS if a != "after" and key in primary_sets[a]]
            stream.write(json.dumps(case, sort_keys=True)+"\n")
    save(run/"audit/comparison.json",dict(complete=True, arms=summaries, equal_proposals_per_arm=5192,
         overlap_primary=overlap(primary_sets), overlap_including_teachers=overlap(raw_sets),
         exclusive_primary={arm:len(hits-set().union(*(s for a,s in primary_sets.items() if a!=arm)))
                            for arm,hits in primary_sets.items()},
         arm_reports_sha256={a:digest(run/"audit"/a/"teacher-excluded.json") for a in ARMS},
         model_catalog_sha256=digest(run/"audit/model-discoveries.jsonl")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--arm",choices=ARMS,help="Score one completed arm; omit to compare the three scored arms")
    args = parser.parse_args()
    if args.arm:
        evaluate_arm(args.run,args.arm)
    else:
        compare(args.run)


if __name__ == "__main__":
    main()
