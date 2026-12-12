"""Replay selected human v3.7 escapes, their isolated laws and premise omissions."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
from unittest.mock import patch

from audit_pivot32 import INPUTS, ROOT, file_hash, read, require, rows, write
from escape_families.stress import CARDINALITY_TESTS
from frontier_meter import meter
import v37_audit_native as native
from v37_timeout import checked_with_counterexample

PROOF = ROOT / "proofs/EscapeLawsV37.lean"
STUDY = ROOT / "evidence/v3.7"
ARCHIVES = {
    "full-menu-multiseed": "b4a1672219a1f7c295a0bd20212c5ac20b4222a325f85dcac305b8d8025b69d6",
    "trained-multiseed": "8489f22fb89968ddbbdf1daa3530e6fea9396de62fce6f3c4a2b746eae834bdc",
}
SCHEDULE = INPUTS / "schedules/heldout.jsonl.gz"
# A shared top-level sig permits overlap without forcing a child or field bound.
SETS = "sig S3 {} sig S0 in S3 {} sig S1 in S3 {} sig S2 in S3 {}"
COVER = SETS.replace("S1 in S3", "S1 in S0").replace("S2 in S3", "S2 in S0")
REL = "sig S3 { F0 : set S3 } sig S0 in S3 {}"
ROWS = REL + " sig S1 in S3 {}"
TARGET = REL + " sig S1 in S0 {}"
DOMAIN = "sig S3 {} sig S0 in S3 { F0 : set S3 }"
RANGE = "sig S3 { F0 : set S0 } sig S0 in S3 {} sig S1 in S3 {}"
SUBTRACT = "453e5b2caf48"
# Unique prefixes resolve to full hashes before any check. Endpoints always come
# from the archive. The choice of law for each pair is a manual correspondence.
SELECT = {
    "carrierCover": (SUBTRACT, "5d8a58d9e15d", COVER),
    "carrierCoverInter": ("bda124f650b2", "5d8a58d9e15d", COVER),
    "subtractOnRight": (SUBTRACT, "17403d579313", SETS),
    "addOnRight": (SUBTRACT, "3c2b6e185a4f", SETS),
    "subtractUnion": (SUBTRACT, "cb858e5c0a54", SETS),
    "subtractTwice": (SUBTRACT, "f28ad28932c8", SETS),
    "liftRows": ("657a0e2d3a8c", "cd4aec68bcbb", TARGET),
    "emptyImage": ("a54e14d544be", "8086c8f14a82", DOMAIN),
    "disjointImage": ("ebfcc0a47cbd", "c0d8402223fa", ROWS),
    "imageAsExcludedPairs": ("6a223e18ede6", "d760cba08b04", ROWS),
    "imageAsNoWitness": ("6a223e18ede6", "17c97e1d4446", ROWS),
    "forbiddenRow": ("d1d8fe15346e", "5d05585ffbdc", TARGET),
    "missingProduct": ("78a6c46ad9c5", "b6b8653eee47", REL),
}
OMIT = {
    **{
        name: {s: COVER.replace(f"{s} in S0", f"{s} in S3") for s in ("S1", "S2")}
        for name in ("carrierCover", "carrierCoverInter")
    },
    "liftRows": {"S1": ROWS},
    "emptyImage": {"domain": REL},
    "forbiddenRow": {"target-bound": ROWS},
}


def register():
    schedule = {r["input_key"]: r for r in rows(SCHEDULE)}
    labels = defaultdict(list)
    rejected = set()
    adapters = {}
    for study, pin in ARCHIVES.items():
        d = STUDY / study
        require(file_hash(d / "SHA256SUMS") == pin, "Archive manifest changed")
        hashes = {n: h for h, n in (l.split("  ", 1) for l in (d / "SHA256SUMS").read_text().splitlines())}
        policy = "policies.json" if study == "trained-multiseed" else "design.json"
        for f in (policy, "audit/pairs.jsonl.gz"):
            require(file_hash(d / f) == hashes[f], "Archived inputs changed")
        cfg = read(d / policy)
        adapters[study] = (cfg["adapter_sha256"] if policy == "design.json"
                           else {a: p["adapter_sha256"] for a, p in cfg["policies"].items()})
        for r in rows(d / "audit/pairs.jsonl.gz"):
            key = r["input_key"], r["normalized_candidate"]
            require(r["origin"] == schedule[key[0]]["origin"], "Origin drift")
            if r["pooled_stress"] == "counterexample":
                rejected.add(key)
                continue
            require(r["pooled_stress"] in ("outside_selection", "passed_all_stress_bounds"), "Unknown verdict")
            for label, a in r["arms"].items():
                if r["origin"] == "alloy4fun" and a["stage"] == "model":
                    labels[key].append((study + "/" + label, a["candidate"]))
            labels.setdefault(key, [])
    surviving = {k: a for k, a in labels.items() if k not in rejected}
    direct = {k: a for k, a in surviving.items() if a}
    require((len(surviving), len(direct)) == (1416, 181), "Unexpected search cohort")
    fresh = STUDY / "next-native-audit/pairs.jsonl.gz"
    require(file_hash(fresh) == "5cc189b4f2ff702ed6cff2528cedf6021c60b0b28bf62eb22e4cd899867f126a",
            "Fresh adjudication changed")
    confirmed = {(r["input_key"], r["normalized_candidate"]): r for r in rows(fresh)
                 if r["pooled_stress"] in ("outside_selection", "passed_all_stress_bounds")}
    require(surviving.keys() == confirmed.keys(), "Different native survivors")
    for pair, records in direct.items():
        for arm, text in records:
            data = confirmed[pair]["arms"][arm]
            require(data["stage"] == "model" and data["candidate"] == text, "Direct pivot drift")
    cases = {}
    for name, (inp, normalized, context) in SELECT.items():
        ((k, n),) = [p for p in direct if p[0].startswith(inp) and p[1].startswith(normalized)]
        label, text = min(direct[k, n], key=lambda item: (len(item[1]), item))
        row = schedule[k]
        contexts = {"original": row["context"], "isolated": context}
        if name == "forbiddenRow":
            contexts["isolated-range"] = RANGE
        contexts.update({"omit-" + key: v for key, v in OMIT.get(name, {}).items()})
        cases[name] = dict(id=row["id"], input_key=k, normalized_candidate=n, origin=row["origin"],
                           archive_arm=label, source=row["source"], candidate=text, contexts=contexts)
    files = [SCHEDULE, fresh, PROOF, Path(__file__).resolve(), *(
        ROOT / "scripts" / p for p in ("v37_timeout.py", "v37_audit_native.py", "frontier_meter.py",
                                     "instrumentation/SatCounter.java", "escape_families/EscapeTerms.java")
    )]
    return dict(
        acgn_commit=native.COMMIT, pipeline=native.PIPELINE, archive_manifest_sha256=ARCHIVES,
        archived_adapter_sha256=adapters, inference_or_training=False,
        sources={str(p.relative_to(ROOT)): file_hash(p) for p in files},
        selection="Manual examples from 181 human direct pivots in the 1416-pair union. No yield estimate.",
        gates="For original and isolated controls require distinct CanDis keys, no command rules, Rewarder 1, "
              "SAT4J nonconstant equivalence at 3/3, 4/4, 5/4 and no mismatch at 8/3, 8/4, 16/4 even without #.",
        omission="Drop one specified premise. Require a concrete SAT4J mismatch at 3/3.",
        cases=cases,
    )


def prove():
    text = PROOF.read_text()
    names = re.findall(r"^theorem (\w+)\b", text, re.M)
    require(sorted(names) == sorted([*SELECT, "missingTuple"]), "Unexpected Lean declarations")
    commands = "".join(f"\n#print axioms EscapeLawsV37.{n}" for n in names)
    answer = subprocess.run(["lean", "-DwarningAsError=true", "--stdin"], input=text + commands + "\n",
                            capture_output=True, text=True)
    require(answer.returncode == 0, answer.stdout + answer.stderr)
    deps = {}
    for line in answer.stdout.splitlines():
        m = re.fullmatch(r"'EscapeLawsV37\.(\w+)' (?:does not depend on any axioms|depends on axioms: \[(.+)\])", line)
        require(m, line)
        deps[m[1]] = (m[2] or "").replace(",", " ").split()
        require(set(deps[m[1]]) <= {"propext", "Classical.choice", "Quot.sound"}, line)
    require(sorted(names) == sorted(deps), "Missing Lean receipt")
    return dict(version=subprocess.check_output(["lean", "--version"], text=True).strip(),
                source_sha256=file_hash(PROOF), theorem_axioms=deps)


@contextmanager
def metered_workers(tmp):
    with meter(tmp, native.RELEASE) as counters:
        # javac has a modular main class with "/" in its name. It only compiles
        # the auxiliary parsers, and never calls the solver.
        Path(tmp, "observations/jdk.compiler").mkdir()
        with native.workers() as workers, native.term_worker(tmp) as request:
            yield counters, workers, request


def replay(design, out):
    start = time.monotonic()
    costs = []
    write(out / "lean.json", prove())
    with tempfile.TemporaryDirectory() as tmp, metered_workers(tmp) as (counters, workers, request), \
            patch.object(native, "checked_native", checked_with_counterexample):
        results = {}
        for name, case in design["cases"].items():
            for label, context in case["contexts"].items():
                ident = name + "/" + label
                endpoints = dict(id=ident, context=context, source=case["source"], candidate=case["candidate"])
                if label.startswith("omit-"):
                    results[ident] = request(**endpoints, scope=3, bitwidth=3)
                else:
                    item = native.score(*workers, endpoints, case["candidate"])
                    item["trees"] = request(**endpoints)
                    item["stress"] = [request(**endpoints, scope=s, bitwidth=b) for s, b in CARDINALITY_TESTS]
                    results[ident] = item
                costs.append(dict(case=ident, wall_s=time.monotonic()-start, cuda_stream_s=0, **counters()))
    write(out / "controls.json", results)
    write(out / "resource-curves.json", costs)


def validate(design, out):
    results = read(out / "controls.json")
    costs = read(out / "resource-curves.json")
    all_cases = set()
    positive = 0
    for name, case in design["cases"].items():
        for label in case["contexts"]:
            ident = name + "/" + label
            all_cases.add(ident)
            d = results[ident]
            if label.startswith("omit-"):
                require(d["solver"] == "sat4j" and d["scope"] == d["bitwidth"] == 3
                        and d["mismatch"] is True and d["source"] != d["candidate"] and d["assignments"], ident)
                continue
            v = d["scope3"]
            require(v["accepted"] and v["typed"] and v["pipeline"] == native.PIPELINE and not d["unresolved"]
                    and v["rewarder_score"] == v["correctness_reward"] == 1 and v["command_rules"] == []
                    and v["canonical_equal"] is False and v["source_canonical"] != v["candidate_canonical"], ident)
            if label == "original":
                require(d["normalized_candidate"] == case["normalized_candidate"], ident)
            for side in ("source", "candidate"):
                require(v[side + "_ast_sha256"] == d["trees"][side]["sha256"], ident)
            for x, bounds in zip([v, *d["scopes4_5"]], [(3, 3), (4, 4), (5, 4)], strict=True):
                require(x["status"] == "BOUNDED_EQUIVALENT" and x["solver"] == "sat4j"
                        and (x["scope"], x["bitwidth"]) == bounds and x["counterexample"] is False
                        and x["positive_sat"] and x["negative_sat"], ident)
            for x, bounds in zip(d["stress"], CARDINALITY_TESTS, strict=True):
                require(x["solver"] == "sat4j" and (x["scope"], x["bitwidth"]) == bounds
                        and x["mismatch"] is False, ident)
            positive += 1
    require(all_cases == results.keys() and sorted(all_cases) == sorted(c["case"] for c in costs), "Bad case set")
    require(costs[-1]["sat_calls"] > 0 and all(c["cuda_stream_s"] == 0 for c in costs), "Missing cost evidence")
    require(all(b[k] >= a[k] for a, b in zip(costs, costs[1:]) for k in ("wall_s", "sat_calls")), "Bad counters")
    proof = read(out / "lean.json")
    require(proof["source_sha256"] == file_hash(PROOF), "Proof hash drift")
    return dict(human_pairs=len(SELECT), human_inputs=len({r["input_key"] for r in design["cases"].values()}),
                isolated=positive-len(SELECT), counterexamples=len(results)-positive, lean_theorems=len(proof["theorem_axioms"]),
                total_sat_calls=costs[-1]["sat_calls"], wall_s=costs[-1]["wall_s"], cuda_stream_s=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, help="Create fresh controls in a new directory")
    parser.add_argument("--check-lean", action="store_true", help="Recheck the installed kernel's proof dependencies")
    args = parser.parse_args()
    out = args.new or STUDY / "escape-laws-lean"
    design = register()
    if args.new:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "design.json", design)
        replay(design, out)
    else:
        require(read(out / "design.json") == design, "Evidence no longer matches registration")
    summary = validate(design, out)
    if args.check_lean:
        require(prove()["theorem_axioms"] == read(out / "lean.json")["theorem_axioms"], "Lean dependencies changed")
    if args.new:
        write(out / "summary.json", summary)
    else:
        require(read(out / "summary.json") == summary, "Summary drift")
    seal = "".join(f"{file_hash(p)}  {p.name}\n" for p in sorted(out.iterdir()) if p.name != "SHA256SUMS")
    if args.new:
        (out / "SHA256SUMS").write_text(seal)
    else:
        require((out / "SHA256SUMS").read_text() == seal, "Manifest mismatch")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
