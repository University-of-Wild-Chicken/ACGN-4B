#!/usr/bin/env python3
"""Recheck the prior complete CPU and three-seed neural discoveries on frozen CanDis v3.7."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_pivot32 import (
    INPUTS,
    ROOT,
    equivalent,
    file_hash,
    read,
    require,
    rows,
    write,
)
from fullmenu406_verify import bounded_verdict
from v37_audit_native import (
    COMMIT,
    PIPELINE,
    STUDY,
    check_or_write,
    publish_rows,
    schedule,
    score,
    workers,
)

from rl.equality_explorer.score_exclusion import input_key

OLD = ROOT / "evidence/v3.6"
SEALED = {
    "full-menu-406/cpu-audit/pairs.jsonl.gz": "8bec0d9e02233d098478205b6fac275729e2a1dd1a09bb2a635bb253332f044a",
    "full-menu-multiseed/audit/bounded.jsonl.gz": "8d838902d660297f537ab658f392caee41fe4e11d07928e33480c5e3ed8bab18",
    "full-menu-multiseed/audit/pairs.jsonl.gz": "76bac5cc36894e0a8f19e8976f9795c2e61866af45f6f09e44e7cebe4c41b756",
}
FILES = ("native.jsonl.gz", "references.json", "controls.json", "summary.json")


def original():
    require(
        all(file_hash(OLD / p) == h for p, h in SEALED.items()),
        "Changed historical evidence",
    )
    example = {}
    for c in rows(OLD / "full-menu-406/cpu-audit/pairs.jsonl.gz"):
        k, t = c["input_key"], c["candidate"]
        require(
            not c["checks"] and (k, t) not in example, "Wrong historical CPU positives"
        )
        example[k, t] = {
            "n": c["normalized_candidate"],
            "source_ast": c["source_ast"],
            "candidate_ast": c["candidate_ast"],
            "roles": ["cpu/" + c["stage"]],
            "old_stress": "outside_selection",
        }
    pairs = {
        (r["input_key"], r["normalized_candidate"]): r
        for r in rows(OLD / "full-menu-multiseed/audit/pairs.jsonl.gz")
    }
    for c in rows(OLD / "full-menu-multiseed/audit/bounded.jsonl.gz"):
        k, t, n = c["input_key"], c["candidate"], c["normalized_candidate"]
        p = pairs[k, n]
        methods = sorted(a for a, v in p["arms"].items() if v["candidate"] == t)
        require(
            (k, t) not in example and bool(methods), "Wrong historical neural positives"
        )
        example[k, t] = {
            "n": n,
            "source_ast": c["scope3"]["source_ast_sha256"],
            "candidate_ast": c["scope3"]["candidate_ast_sha256"],
            "roles": methods,
            "old_stress": p["pooled_stress"],
        }
    require(len(example) == 2501 and len(pairs) == 1228, "Wrong historical study")
    return example


def references(norm, inputs, cases):
    teachers = defaultdict(set)
    for d in rows(INPUTS / "cohort/dataset/examples.jsonl"):
        if d["split"] == "test":
            teachers[input_key(d)].add(d["target"])
    res = {}
    for k in sorted({k for k, t in cases}):
        r = inputs[k]
        src = norm.normalize(r["context"], r["source"])
        known = [norm.normalize(r["context"], t) for t in sorted(teachers[k])]
        require(
            known
            and not src.get("unresolved_obligations")
            and all(not v.get("unresolved_obligations") for v in known),
            "Unresolved historical input or teacher",
        )
        res[k] = {
            "source": src["normalized_sha256"],
            "source_ast": src["ast_sha256"],
            "teachers": sorted({v["normalized_sha256"] for v in known}),
        }
    return res


def controls(work):
    context = "sig S0 {}\nsig S1,S2,S3,S4 in S0 {}"
    left = "(S1 - S2) + S2 = S4"
    tests = [
        ("RexGen absorption", left, "S1 + S2 = S4", True),
        ("different added relation", "(S1 - S2) + S3 = S4", "S1 + S3 = S4", False),
    ]
    out = []
    for num, (name, source, target, positive) in enumerate(tests, 1):
        p = score(*work, {"id": str(num), "context": context, "source": source}, target)
        v = p["scope3"]
        require(
            v["pipeline"] == PIPELINE
            and v["canonical_equal"] == positive
            and (
                equivalent(v, 3)
                and all(equivalent(x, s) for x, s in zip(p["scopes4_5"], (4, 5)))
                if positive
                else v["counterexample"] is True
            ),
            "v3.7 treatment of RexGen control differs",
        )
        out.append(
            dict(name=name, context=context, source=source, candidate=target, **p)
        )
    return out


def run(out, native):
    originals, inputs = original(), schedule()
    if native:
        out.mkdir(parents=True, exist_ok=True)
        with workers() as work:
            write(out / "controls.json", controls(work))
            write(out / "references.json", references(work[0], inputs, originals))

            def generate():
                for (k, t), item in sorted(originals.items()):
                    p = score(*work, inputs[k], t)
                    yield dict(input_key=k, candidate=t, **p)

            publish_rows(out / "native.jsonl.gz", generate())
    else:
        check_or_write(out, FILES, False)
    refs = read(out / "references.json")
    sets = defaultdict(lambda: defaultdict(set))
    spellings = Counter()
    observed = set()
    records = defaultdict(list)
    for p in rows(out / "native.jsonl.gz"):
        k, t = p["input_key"], p["candidate"]
        orig = originals[k, t]
        require((k, t) not in observed, "Duplicate native spelling")
        observed.add((k, t))
        v = p["scope3"]
        require(
            v["source_ast_sha256"] == orig["source_ast"] == refs[k]["source_ast"]
            and v["candidate_ast_sha256"] == orig["candidate_ast"],
            "Changed parsed historical endpoint",
        )
        same_bounds = (
            equivalent(v, 3)
            and v.get("accepted")
            and v.get("correctness_reward") == 1
            and v.get("rewarder_score") == 1
            and all(
                equivalent(x, s) for x, s in zip(p["scopes4_5"], (4, 5), strict=True)
            )
        )
        if v.get("canonical_equal") is True:
            outcome = "recognized_structurally"
        elif v.get("command_rules"):
            outcome = "recognized_by_command"
        elif v.get("canonical_status") == "CANONICAL_ERROR":
            outcome = "canonical_unresolved"
        elif bounded_verdict(p, refs[k]) == "verified":
            outcome = "still_outside"
        else:
            outcome = "other_failed_gate"
        spellings[outcome] += 1
        require(
            v.get("pipeline") == PIPELINE or outcome == "canonical_unresolved",
            "Incorrect release",
        )
        methods = orig["roles"]
        for role in {
            "all_cpu" if methods[0].startswith("cpu/") else "all_neural",
            *methods,
        }:
            pair = (k, orig["n"])
            records[role, pair].append(outcome)
            sets[role]["raw_registered"].add(pair)
            if orig["old_stress"] != "counterexample":
                sets[role]["previously_surviving"].add(pair)
                if outcome == "still_outside":
                    sets[role]["previously_surviving_with_v37_positive_spelling"].add(
                        pair
                    )
            if not same_bounds:
                sets[role]["changed_bounded_evidence"].add(pair)
            if p["normalized_candidate"] != orig["n"]:
                sets[role]["changed_normalized_key"].add(pair)
    require(observed == set(originals), "Missing historical surface")
    for (role, pair), labels in records.items():
        if "still_outside" in labels:
            sets[role]["any_still_outside_spelling"].add(pair)
        if all(s.startswith("recognized_") for s in labels):
            sets[role]["all_spellings_recognized"].add(pair)
        if any(s.startswith("recognized_") for s in labels):
            sets[role]["any_recognized_spelling"].add(pair)
        if all(s == "canonical_unresolved" for s in labels):
            sets[role]["all_spellings_unresolved"].add(pair)
    choices = (
        "raw_registered",
        "previously_surviving",
        "previously_surviving_with_v37_positive_spelling",
        "any_still_outside_spelling",
        "any_recognized_spelling",
        "all_spellings_recognized",
        "all_spellings_unresolved",
        "changed_normalized_key",
        "changed_bounded_evidence",
    )
    summary = {
        "acgn_commit": COMMIT,
        "pipeline": PIPELINE,
        "source_files": SEALED,
        "exact_spellings": dict(spellings),
        "groups": {},
    }
    for role, pools in sorted(sets.items()):
        summary["groups"][role] = {}
        for choice in choices:
            sub = pools[choice]
            humans = {k for k, n in sub if inputs[k]["origin"] == "alloy4fun"}
            summary["groups"][role][choice] = {
                "pairs": len(sub),
                "inputs": len({k for k, n in sub}),
                "human_inputs": len(humans),
            }
    summary["note"] = (
        "Replayed archived v3.6 winners only on their original declarations. The previous cardinality exclusions are inherited for the previously-surviving column. A normalized pair persists if any originally credited spelling remains eligible. No new trajectories or reward updates are represented."
    )
    if native:
        write(out / "summary.json", summary)
    else:
        require(read(out / "summary.json") == summary, "Cross-release counts differ")
    check_or_write(out, FILES, native)
    print(summary["exact_spellings"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY / "transfer")
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    run(args.output, args.native)
