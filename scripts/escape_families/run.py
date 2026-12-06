#!/usr/bin/env python3
"""Mine the two archived escape cohorts or replay their published first-order certificates."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile

import z3

from abstraction import instantiation, synthesize, terms, transfer_proofs
from logic import names_and_constraints
from classify import classify
from cluster import cluster, support
from cohort import (
    COMMIT,
    ROOT,
    attach_terms,
    collect,
    emit_gzip,
    file_hash,
    java_worker,
    read,
    require,
    rows,
)
from report import render
from stress import stress_pair

STUDY = ROOT / "evidence/v3.6/escape-families"
LIMIT = 100000
DEADLINE = 30
POSITIVE_CATEGORIES = {
    "unconditional",
    "vacuous_guard",
    "universe_cardinality_dependent",
    "declaration_dependent",
}
PROVEN = {"unconditionally_valid", "declaration_guarded_valid"}


def references(obj, obligations):
    """Intern every positive SMT query. Hash raw UTF-8 as consumed by the replay solver."""
    if isinstance(obj, list):
        return [references(v, obligations) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k != "smt2":
            out[k] = references(v, obligations)
            continue
        texts = v if isinstance(v, list) else [v]
        ids = []
        for t in texts:
            h = sha256(t.encode()).hexdigest()
            obligations[h] = t
            ids.append(h)
        out["smt2_ids"] = ids
    return out


def merge_stress(case, checks):
    case["original_context_stress"] = checks
    if any(v.get("mismatch") is True for v in checks):
        cl = case["classification"]
        if (
            cl["category"] in POSITIVE_CATEGORIES
            or case.get("certified_local_schemas")
            or case.get("guarded_local_schemas")
            or case.get("abstraction_cover")
        ):
            raise ValueError(
                "Larger-scope counterexample contradicts an unbounded proof: "
                + case["pair_id"]
            )
        cl["prior_to_stress"] = cl["category"]
        cl["category"] = "counterexample_at_larger_scope"


def counts(records):
    by_id = {r["pair_id"]: r for r in records}
    measure = lambda rs: support([r["pair_id"] for r in rs], by_id)
    cohorts = {}
    for name in ("union", "hybrid_only", "human_neural_off_menu"):
        sample = [r for r in records if name == "union" or r[name]]
        cats = sorted({r["classification"]["category"] for r in sample})
        cohorts[name] = dict(
            total=measure(sample),
            categories={
                cat: measure(
                    [r for r in sample if r["classification"]["category"] == cat]
                )
                for cat in cats
            },
        )
    return cohorts


def summarize(records, miner, abstraction):
    by_id = {r["pair_id"]: r for r in records}

    def measure(ids):
        return support(set(ids), by_id)

    def fitted(templates):
        stats = {}
        for status in sorted({r["proof"]["status"] for r in templates}):
            rs = [v for v in templates if v["proof"]["status"] == status]
            independent = [v for v in rs if v["support"]["human_parents"] >= 2]
            stats[status] = dict(
                total=len(rs),
                matched=measure(i for v in rs for i in v["match_ids"]),
                two_or_more_parents=len(independent),
                matched_by_two_or_more_parents=measure(
                    i for v in independent for i in v["match_ids"]
                ),
            )
        return stats

    by_probe = {}
    for r in records:
        for c in r["original_context_stress"]:
            frag = (
                "cardinality"
                if "CARDINALITY" in str([r["source_tree"], r["candidate_tree"]])
                else "closure"
            )
            k = f"{frag}_scope{c['scope']}_width{c['bitwidth']}"
            status = c.get("status", "sat" if c.get("mismatch") else "unsat")
            by_probe.setdefault(k, Counter())[status] += 1
    totals = Counter(r["human_parent"] for r in records)
    return dict(
        acgn_commit=COMMIT,
        z3_version=z3.get_full_version(),
        rlimit=LIMIT,
        stress_timeout_seconds=DEADLINE,
        cohorts=counts(records),
        cohort_intersection=measure(
            r["pair_id"]
            for r in records
            if r["hybrid_only"] and r["human_neural_off_menu"]
        ),
        stress=by_probe,
        anti_unifiers=dict(
            hypothesis_groups=miner["candidate_groups"],
            distinct_proposals=len(miner["proposals"]),
            statuses=fitted(miner["proposals"]),
            unconditional_greedy_cover=len(miner["greedy_cover"]),
        ),
        abstraction=dict(
            statuses=fitted(abstraction["rules"]),
            combined_greedy_cover=len(abstraction["greedy_cover"]),
        ),
        structural_clusters=len({r["core"]["structural_cluster"] for r in records}),
        parents_by_pairs=dict(sorted(Counter(totals.values()).items())),
        additional_guarded_reductions=measure(
            r["pair_id"]
            for r in records
            if r["classification"]["category"] == "declaration_dependent"
            and r["classification"].get("guard")
        ),
    )


def source_hashes():
    names = (
        "EscapeTerms.java",
        "abstraction.py",
        "classify.py",
        "cluster.py",
        "cohort.py",
        "logic.py",
        "report.py",
        "run.py",
        "stress.py",
    )
    return {name: file_hash(Path(__file__).with_name(name)) for name in names}


def tree_hash(tree):
    digest = sha256()

    def visit(t):
        label = t[0].encode()
        digest.update(struct.pack(">II", len(label), len(t) - 1))
        digest.update(label)
        for child in t[1:]:
            visit(child)

    visit(tree)
    return digest.hexdigest()


def publish(directory, records, miner, abstraction):
    directory.mkdir(parents=True, exist_ok=True)
    obligations = {}
    sanitized = [references(r, obligations) for r in records]
    emit_gzip(directory / "pairs.jsonl.gz", sanitized)
    for name, document in (("anti-unifiers", miner), ("abstractions", abstraction)):
        emit_gzip(directory / (name + ".json.gz"), [references(document, obligations)])
    emit_gzip(
        directory / "obligations.jsonl.gz",
        [dict(id=k, smt2=v) for k, v in sorted(obligations.items())],
    )
    summary = summarize(records, miner, abstraction)
    summary["unsat_obligations"] = len(obligations)
    summary["source_sha256"] = source_hashes()
    (directory / "summary.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n"
    )
    (directory / "results.md").write_text(render(summary, records, miner, abstraction))
    names = (
        "abstractions.json.gz",
        "anti-unifiers.json.gz",
        "obligations.jsonl.gz",
        "pairs.jsonl.gz",
        "results.md",
        "summary.json",
    )
    (directory / "SHA256SUMS").write_text(
        "".join(f"{file_hash(directory/name)}  {name}\n" for name in names)
    )


def replay(directory):
    """Verify the sealed cohort, all published positive assertions and their SMT-LIB encodings."""
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        require(file_hash(directory / name) == expected, name + " hash changed")
    records = list(rows(directory / "pairs.jsonl.gz"))
    reference = collect()
    require(len(records) == len(reference), "Cohort size changed")
    for new, original in zip(records, reference):
        require(
            all(new[k] == v for k, v in original.items()),
            "Changed source evidence " + original["pair_id"],
        )
        require(
            [tree_hash(new[side + "_tree"]) for side in ("source", "candidate")]
            == original["ast_digests"],
            "Archived parser tree changed",
        )
        cl = new["classification"]
        if cl["category"] in POSITIVE_CATEGORIES:
            require(bool(cl["smt2_ids"]), "Missing positive classification query")
        if cl.get("guard"):
            require(len(cl["guard"]["smt2_ids"]) == 2, "Missing guard reduction query")
        for probe in [cl["relaxed_alloy"], cl.get("forced_relaxed_witness", {})] + new[
            "original_context_stress"
        ]:
            if probe.get("mismatch"):
                require(
                    probe["source"] != probe["candidate"]
                    and isinstance(probe["assignments"], dict),
                    "Incomplete native witness",
                )
        if cl["category"] == "counterexample_at_larger_scope":
            require(
                any(p.get("mismatch") for p in new["original_context_stress"]),
                "Missing native original-context counterexample",
            )
            require(
                not (
                    new.get("certified_local_schemas")
                    or new.get("guarded_local_schemas")
                    or new.get("abstraction_cover")
                ),
                "Counterexample matches a certified schema",
            )
    (miner,) = rows(directory / "anti-unifiers.json.gz")
    (abstraction,) = rows(directory / "abstractions.json.gz")
    for rule in miner["proposals"] + abstraction["rules"]:
        if rule["proof"]["status"] in PROVEN:
            require(bool(rule["proof"]["smt2_ids"]), "Missing positive schema query")
    rules = {rule["id"]: rule for rule in abstraction["rules"]}
    for r in records:
        link = r["classification"].get("schema_transfer")
        if link:
            rule = rules[link["rule"]]
            fit = instantiation(
                rule,
                names_and_constraints(r["context"]),
                [terms(r, False), terms(r, True)],
            )
            require(
                fit is not None
                and link == dict(rule=rule["id"], **fit)
                and r["classification"]["smt2_ids"] == rule["proof"]["smt2_ids"],
                "Cannot reconstruct structural proof transfer",
            )
    expected = read(directory / "summary.json")
    require(
        expected["source_sha256"] == source_hashes(),
        "Study source differs from archived version",
    )
    observed = json.loads(json.dumps(summarize(records, miner, abstraction)))
    require(
        all(expected[k] == v for k, v in observed.items()),
        "Derived quantitative summary differs",
    )
    all_ids = set()

    def walk(obj):
        if isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, dict):
            all_ids.update(obj.get("smt2_ids", []))
            for v in obj.values():
                walk(v)

    for obj in (records, miner, abstraction):
        walk(obj)
    solved = set()
    for entry in rows(directory / "obligations.jsonl.gz"):
        h, q = entry["id"], entry["smt2"]
        require(
            h == sha256(q.encode()).hexdigest() and h not in solved,
            "Bad obligation identity",
        )
        # Parsing SMT-LIB can allocate symbols differently from constructing the AST. Quantifier
        # instantiation is sensitive to that order. Retry only UNKNOWN; a SAT result is fatal.
        for seed in (0, 1, 2, 3):
            ctx = z3.Context()
            solver = z3.Solver(ctx=ctx)
            solver.set(rlimit=1000000 if seed == 0 else 4000000, random_seed=seed)
            solver.from_string(q)
            result = solver.check()
            if result != z3.unknown:
                break
        require(result == z3.unsat, "SMT replay failed " + h)
        solved.add(h)
    require(
        solved == all_ids and len(solved) == expected["unsat_obligations"],
        "Missing or orphan SMT obligations",
    )
    print(
        f"Replayed {len(solved)} UNSAT obligations and joined {len(records)} native-verified pairs."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=STUDY)
    p.add_argument(
        "--replay",
        action="store_true",
        help="read and verify previously generated evidence",
    )
    args = p.parse_args()
    if args.replay:
        replay(args.output)
        return
    from rl.equality_explorer.verifier_build import verify_build

    verify_build(
        ROOT / "build/verifier/classes",
        ROOT / "build/normalizer",
        ROOT / ".deps/acgn-v3.6",
    )
    records = collect()
    with tempfile.TemporaryDirectory() as tmp, java_worker(Path(tmp)) as request:
        attach_terms(records, request)
        for r in records:
            r["classification"] = classify(r, request, LIMIT)
        miner = cluster(records, request, LIMIT)
        abstraction = synthesize(records, LIMIT)
        transfer_proofs(records, abstraction["rules"])
        for r in records:
            checks = stress_pair(
                request,
                **{
                    k: r[k]
                    for k in (
                        "pair_id",
                        "context",
                        "source",
                        "candidate",
                        "source_tree",
                        "candidate_tree",
                    )
                },
                deadline=DEADLINE,
            )
            merge_stress(r, checks)
    publish(args.output, records, miner, abstraction)
    replay(args.output)


if __name__ == "__main__":
    main()
