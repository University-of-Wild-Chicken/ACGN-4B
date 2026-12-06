#!/usr/bin/env python3
"""Audit the common CPU discoveries at the registered bounds and stress cardinalities."""
import argparse
from collections import Counter
from pathlib import Path
import tempfile

from audit_pivot32 import (
    INPUTS,
    ROOT,
    decision,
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
from escape_full_root import publish_json

STUDY = ROOT / "evidence/v3.6/full-menu-406"


def collect(screen, full):
    schedule = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    ref_dir = ROOT / "evidence/v3.6/pivot-search-32/audit"
    refs = read(ref_dir / "references.json")
    require(
        file_hash(ref_dir / "references.json")
        == read(ref_dir / "receipt.json")["audit_files"]["references.json"],
        "Changed exclusions",
    )
    earlier = ROOT / "evidence/v3.6/escape-study"
    proof = earlier / "discovery-proof.jsonl.gz"
    require(
        file_hash(proof)
        == read(earlier / "search-comparison.json")["proof"]["proof_sha256"],
        "Changed independent CPU replay",
    )
    previous = {(r["input_key"], r["candidate"]): r for r in rows(proof)}
    report, stream = load_draws(screen)
    for line in (full / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        require(file_hash(full / f) == h, "Changed full-menu ledger")
    require(
        read(full / "summary.json")["cpu_draws_sha256"] == report["draws_sha256"],
        "Different CPU screen",
    )
    cases = {}

    def add(p, stage):
        k, n = p["input_key"], p["normalized_candidate"]
        require(decision(p, refs[k]) == "verified", "Incomplete bounded qualification")
        v = p["scope3"]
        cases[k, p["candidate"]] = dict(
            input_key=k,
            candidate=p["candidate"],
            normalized_candidate=n,
            stage=stage,
            source_ast=v["source_ast_sha256"],
            candidate_ast=v["candidate_ast_sha256"],
        )

    for r in stream:
        if not r["discovery"]:
            continue
        k, candidate = r["input_key"], r["candidate"]
        p = previous[k, candidate]
        require(
            p["normalized_candidate"] == r["normalized_candidate"]
            and decision(p, refs[k]) == "verified",
            "Different prior native decision",
        )
        for f in (
            "source_ast_sha256",
            "candidate_ast_sha256",
            "source_canonical",
            "candidate_canonical",
        ):
            require(
                p["scope3"][f] == r["verification"][f], "Independent CPU check differs"
            )
        add(
            {**p, "scope3": r["verification"], "scopes4_5": r["scopes4_5"]}, "multi_hop"
        )
    capped_hits = {k for k, _ in cases}
    require(
        len(cases) == 1065 and len(capped_hits) == 208, "Incomplete 32-slot CPU pass"
    )
    extra = {
        (r["input_key"], text, r["normalized_candidate"])
        for r in rows(full / "verified.jsonl.gz")
        for text in r["verified_spellings"]
    }
    native = set()
    for p in rows(full / "native.jsonl.gz"):
        if p["decision"] == "verified":
            require(p["input_key"] not in capped_hits, "Overlapping routing stages")
            add(p, "full_root")
            native.add((p["input_key"], p["candidate"], p["normalized_candidate"]))
    require(
        extra == native and len({k for k, _, _ in native}) == 35,
        "Incomplete unrestricted CPU pass",
    )
    require(
        len({(p["input_key"], p["normalized_candidate"]) for p in cases.values()})
        == 1100,
        "Incomplete shared discoveries",
    )
    receipts = dict(
        cpu_draws_sha256=report["draws_sha256"],
        full_root_sha256=file_hash(full / "native.jsonl.gz"),
        independent_multi_hop_sha256=file_hash(proof),
        schedule_sha256=payload_hash(INPUTS / "schedules/heldout.jsonl"),
    )
    return cases, schedule, receipts


def probe(cases, schedule):
    with tempfile.TemporaryDirectory() as tmp, java_worker(Path(tmp)) as request:
        for (k, text), p in sorted(cases.items()):
            r = schedule[k]
            common = dict(context=r["context"], source=r["source"], candidate=text)
            pair = k + "/" + p["normalized_candidate"]
            ast = request(id=pair, **common)
            for side in ("source", "candidate"):
                require(ast[side]["sha256"] == p[side + "_ast"], "Different parsed AST")
            checks = stress_pair(
                request,
                pair_id=pair,
                **common,
                source_tree=ast["source"]["tree"],
                candidate_tree=ast["candidate"]["tree"],
                include_closure=False
            )
            yield {**p, "checks": checks}


def summarize(records, cases, schedule):
    observed = set()
    keys = {}
    outcomes = Counter()
    for r in records:
        surface = r["input_key"], r["candidate"]
        p = cases[surface]
        require(
            surface not in observed and all(r[f] == v for f, v in p.items()),
            "Changed, unknown or repeated CPU surface",
        )
        observed.add(surface)
        checks = r["checks"]
        # In the masked printed grammar, '#' is the terminal for CARDINALITY.
        include = "#" in r["candidate"] or "#" in schedule[r["input_key"]]["source"]
        require(
            [(c["scope"], c["bitwidth"]) for c in checks]
            == (list(CARDINALITY_TESTS) if include else []),
            "Missing cardinality test",
        )
        statuses = set()
        for c in checks:
            if "mismatch" in c:
                status = "refuted" if c["mismatch"] else "passed"
                if c["mismatch"]:
                    require(
                        c["source"] != c["candidate"] and c.get("assignments"),
                        "Missing counterexample assignment",
                    )
            else:
                status = c["status"]
                require(
                    status in ("timeout", "worker_failure"),
                    "Unrecognized solver result",
                )
            outcomes[status] += 1
            statuses.add(status)
        key = r["input_key"], r["normalized_candidate"]
        keys.setdefault(key, set()).update(statuses)
    require(observed == set(cases), "Incomplete surface ledger")

    def report(eligible):
        return {
            origin: dict(
                discoveries=sum(
                    origin == "all" or schedule[k]["origin"] == origin
                    for k, _ in eligible
                ),
                hit_inputs=len(
                    {
                        k
                        for k, _ in eligible
                        if origin == "all" or schedule[k]["origin"] == origin
                    }
                ),
            )
            for origin in ("all", "alloy4fun", "synthetic")
        }

    kept = {p for p, s in keys.items() if "refuted" not in s}
    conclusive = {
        p for p in kept if not keys[p].intersection({"timeout", "worker_failure"})
    }
    return dict(
        registered=report(keys),
        after_observed_counterexamples=report(kept),
        after_excluding_inconclusive=report(conclusive),
        cardinality_pairs=sum(bool(s) for s in keys.values()),
        refuted_pairs=len(keys) - len(kept),
        inconclusive_only_pairs=len(kept) - len(conclusive),
        queries=outcomes,
    )


def run(screen, full, out, native):
    cases, schedule, receipts = collect(screen, full)
    path = out / "pairs.jsonl.gz"
    if native:
        out.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        emit_gzip(partial, probe(cases, schedule))
        partial.replace(path)
    result = dict(
        **receipts,
        ledger_sha256=file_hash(path),
        **summarize(rows(path), cases, schedule)
    )
    if native:
        publish_json(out / "summary.json", result)
    else:
        require(
            read(out / "summary.json") == result,
            "CPU cardinality audit differs from archive",
        )
    print(result["after_observed_counterexamples"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, default=STUDY / "cpu-screen")
    parser.add_argument("--full-root", type=Path, default=STUDY / "full-root")
    parser.add_argument("--output", type=Path, default=STUDY / "cpu-audit")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    run(args.screen, args.full_root, args.output, args.native)
