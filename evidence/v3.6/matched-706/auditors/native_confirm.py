#!/usr/bin/env python3
"""Independently run fresh JVMs on all credited, potentially creditable and CanDis-error surfaces of one full arm."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equivalent(result, scope):
    return (result.get("solver") == "sat4j" and result.get("scope") == scope
            and result.get("bitwidth") == (3 if scope == 3 else 4)
            and result.get("maxseq") == scope and result.get("status") == "BOUNDED_EQUIVALENT"
            and result.get("counterexample") is False and result.get("positive_sat") is True
            and result.get("negative_sat") is True)


def outside(v):
    return (v.get("canonical_equal") is False and v.get("command_rules") == []
            and all(isinstance(v.get(k), str) and len(v[k]) == 64 for k in ("source_canonical","candidate_canonical"))
            and v["source_canonical"] != v["candidate_canonical"])


def native_fallback(raw, row, text, release, build):
    req = {k: row[k] for k in ("source", "context")}
    req.update(id=raw["id"], candidate=text)
    cp = os.pathsep.join(map(str, [build/"semantic/classes", build/"verifier/classes", release/"lib/*"]))
    result = subprocess.run(["java", "-Xmx768m", "-XX:ActiveProcessorCount=2",
        "-Dorg.slf4j.simpleLogger.defaultLogLevel=error", "-cp", cp, "explorer.SemanticVerifier"],
        cwd=release, input=json.dumps(req)+"\n", text=True, capture_output=True, timeout=90, check=True)
    typed, verdict = map(json.loads, result.stdout.splitlines())
    require(typed == {"event":"typed", "id":raw["id"]}, "Semantic probe typing disagreed")
    require(all(verdict[k] == raw[k] for k in ("id","scope","typed","candidate_ast_sha256","source_ast_sha256")),
            "Semantic probe checked a different formula")
    require(verdict.get("canonical_equal") is None and "command_rules" not in verdict, "Semantic probe claimed CanDis authority")
    return verdict


def native_case(record, text, expected, references, norm, verifier, wider, release, build):
    context = record["context"]
    strict = verifier.score(context, record["source"], text)
    require(strict["status"] not in {"WORKER_ERROR","TIMEOUT","ERROR","SOLVER_ERROR"}, f"Strict worker failed: {strict}")
    unknown = strict["status"] == "CANONICAL_ERROR"
    v = native_fallback(strict, record, text, release, build) if unknown else strict
    keys = ("status","typed","accepted","counterexample","positive_sat","negative_sat","rewarder_score",
            "syntax_reward","correctness_reward","source_ast_sha256","candidate_ast_sha256",
            "canonical_equal","source_canonical","candidate_canonical","command_rules")
    require(all(v.get(k) == expected.get(k) for k in keys), f"Fresh scope-three verdict differs for {record['id']} {text!r}")
    require(unknown == (expected.get("canonical_status") == "CANONICAL_ERROR"), "CanDis determination changed")
    source_key, teachers = references
    candidate = norm.normalize(context, text)
    key = candidate["normalized_sha256"]
    require(candidate["ast_sha256"] == v["candidate_ast_sha256"], "Normalization AST differs from Java parser")
    bounded = equivalent(v, 3) and v.get("accepted") is True and v.get("rewarder_score") == 1 and v.get("correctness_reward") == 1
    checks = None
    if bounded:
        checks = wider.check({**record,"candidate":text})["checks"]
        require(len(checks) == 2 and not any(c["status"] in {"ERROR","TIMEOUT"} for c in checks), "Larger scope worker failed")
    if not bounded:
        outcome = "scope3_" + v["status"]
    elif not all(equivalent(c, s) for c, s in zip(checks, (4,5))):
        outcome = "larger_scope_rejected"
    elif key == source_key:
        outcome = "normalized_input"
    elif key in teachers:
        outcome = "normalized_teacher"
    elif unknown:
        outcome = "can_dis_unknown"
    elif not outside(v):
        outcome = "recognized_or_no_explicit_disagreement"
    elif candidate.get("unresolved_obligations"):
        outcome = "normalization_unknown"
    else:
        outcome = "confirmed"
    return dict(id=record["id"],input_key=record["input_key"],candidate=text,
                normalized_source=source_key,normalized_teacher_keys=sorted(teachers),
                normalized_candidate=key,unresolved_normalization=candidate.get("unresolved_obligations", []),
                canonicalization_unknown=unknown,scope3=v,strict_error=strict if unknown else None,
                scopes4_5=checks,outcome=outcome)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--artifact", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--arm", required=True, choices=("uniform","untuned","direct","sft_rlvr"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    artifact, work, arm = args.artifact.resolve(), args.work.resolve(), args.arm
    sys.path.insert(0, str(artifact))
    from rl.equality_explorer.data import alpha_key
    from rl.equality_explorer import transfer_check
    from rl.equality_explorer.verifier import Verifier
    from rl.equality_explorer.verifier_build import verify_build
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    release = artifact/".deps/acgn-v3.6"
    build = artifact/"build"
    pin = read(artifact/"deps/acgn.json")
    actual = subprocess.check_output(["git","-C",str(artifact),"rev-parse","HEAD"],text=True).strip()
    require(actual == (work/"evidence/artifact-commit.txt").read_text().strip(), "Artifact commit mismatch")
    require(not subprocess.check_output(["git","-C",str(artifact),"status","--porcelain","--untracked-files=no"]), "Dirty artifact")
    verify_build(build/"verifier/classes",build/"normalizer",release)
    lock = read(artifact/"replication/inputs.json")
    scores = work/"scored"/arm
    summary = read(scores/"summary.json")
    draws, discoveries = scores/"draws.jsonl", scores/"discoveries.jsonl"
    sched, corpus = work/"schedules/heldout.jsonl", work/"cohort/dataset/examples.jsonl"
    require(summary["complete"] and summary["arm"] == arm and summary["inputs"] == 649
            and summary["draws"] == 5192 and summary["attempts_per_input"] == 8
            and summary["acgn_commit"] == pin["commit"], "Scoring cohort/release mismatch")
    require(digest(build/"verifier/build.json") == summary["verifier_build_sha256"]
            and digest(draws) == summary["draws_sha256"] and digest(discoveries) == summary["discoveries_sha256"]
            and digest(sched) == lock["schedules/heldout.jsonl"]["sha256"]
            and digest(corpus) == summary["data_sha256"] == lock["cohort/dataset/examples.jsonl"]["sha256"],
            "Score ledger, build, schedule or source corpus digest mismatch")
    known = defaultdict(set)
    for row in records(corpus):
        if row["split"] == "test":
            key = sha256(alpha_key(row["context"]+" "+row["source"]).encode()).hexdigest()
            known[key].add(row["target"])
    history = list(records(sched))
    require(len(history) == len({r["input_key"] for r in history}) == 649, "Duplicate or partial held-out cohort")
    reported = [(a["input_key"],a["normalized_candidate"],a["candidate"],a["first_draw"]) for a in records(discoveries)]
    flags, outcomes, details = [], Counter(), []
    confirmed, unknown_draws, possible, uncertain_norm = set(), 0, set(), set()
    destination = (args.output or work/"evidence/native-confirm"/arm).resolve()
    destination.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="acgn4b-positive-replay-")))
        wider = transfer_check.Worker(transfer_check.build(tmp,release),timeout=60)
        stack.callback(wider.close)
        verifier = stack.enter_context(Verifier(build/"verifier/classes",release,timeout=60))
        norm = stack.enter_context(RewriteNormalizer(build/"normalizer",release,timeout=60))
        ledger = iter(records(draws))
        for record in history:
            k, context = record["input_key"], record["context"]
            refs, cache = None, {}
            for index in range(1,9):
                row = next(ledger)
                require((row["input_key"], row["id"], row["ordinal"]) == (k,record["id"],index), "Wrong order in ledger")
                text, expected = row["candidate"], row["verification"]
                unknown = expected.get("canonical_status") == "CANONICAL_ERROR"
                unknown_draws += unknown
                if not (row["discovery"] or unknown or (expected["accepted"] and expected.get("canonical_equal") is not True)):
                    continue
                if refs is None:
                    source = norm.normalize(context,record["source"])
                    teachers = [norm.normalize(context,t) for t in sorted(known[k])]
                    require(teachers and not any(n.get("unresolved_obligations") for n in [source,*teachers]), "Incomplete source or known teachers")
                    refs = source["normalized_sha256"], {n["normalized_sha256"] for n in teachers}
                if text not in cache:
                    case = native_case(record,text,expected,refs,norm,verifier,wider,release,build)
                    case["ordinals"] = []
                    cache[text] = case
                    details.append(case)
                    outcomes[case["outcome"]] += 1
                case = cache[text]
                case["ordinals"].append(index)
                dst = case["normalized_candidate"]
                ident = k,dst
                require(dst == row["normalized_candidate"], "Fresh normalized candidate differs")
                first = case["outcome"] == "confirmed" and ident not in confirmed
                require(first == row["discovery"], f"Discovery decision differs at {k} ordinal {index}: {case['outcome']}")
                if first:
                    confirmed.add(ident)
                    flags.append((k,dst,text,index))
                if case["outcome"] == "can_dis_unknown":
                    possible.add(ident)
                if case["outcome"] == "normalization_unknown":
                    uncertain_norm.add(ident)
        require(next(ledger,None) is None, "Extra draw groups")
    require(reported == flags and len(confirmed) == summary["discoveries"], "Distinct credited pair list differs")
    require(uncertain_norm-confirmed == {tuple(p) for p in summary.get("verified_pairs_with_unresolved_normalization",[])},
            "Unresolved normalization accounting differs")
    detail_bytes = b"".join((json.dumps(d, sort_keys=True,separators=(",",":"))+"\n").encode() for d in details)
    receipt = dict(arm=arm,artifact_commit=actual,acgn=pin["commit"],fresh_native_workers=True,inputs=len(history),
        draws=5192,candidate_scope="All credited surfaces, accepted surfaces without affirmative canonical equality, and every CanDis exception",
        selected_raw_draws=sum(len(d["ordinals"]) for d in details),checked_input_surfaces=len(details),
        confirmed_distinct=len(confirmed),confirmed_inputs=len({k for k,d in confirmed}),outcomes_by_distinct_surface=outcomes,
        canonical_unknown_draws=unknown_draws,canonical_unknown_surfaces=sum(d["canonicalization_unknown"] for d in details),
        canonical_unknown_distinct_semantic_nonteacher_unconfirmed=len(possible-confirmed),
        normalization_unknown_distinct_semantic_nonteacher_unconfirmed=len(uncertain_norm-confirmed),
        canonical_unknown_pairs=sorted(possible-confirmed),normalization_unknown_pairs=sorted(uncertain_norm-confirmed),
        draw_ledger_sha256=digest(draws),discovery_ledger_sha256=digest(discoveries),schedule_sha256=digest(sched),
        corpus_sha256=digest(corpus),verifier_build_sha256=summary["verifier_build_sha256"],
        source_sha256=digest(Path(__file__)),details_sha256=sha256(detail_bytes).hexdigest(),complete=True)
    for name, payload in [("verdicts.jsonl",detail_bytes),("receipt.json",(json.dumps(receipt,indent=2,sort_keys=True)+"\n").encode())]:
        target = destination/name
        if target.exists():
            require(target.read_bytes() == payload, f"Existing audit differs at {target}")
        else:
            with tempfile.NamedTemporaryFile(dir=destination,delete=False) as stage:
                stage.write(payload)
                temp = Path(stage.name)
            os.replace(temp,target)
    print(json.dumps(receipt,sort_keys=True))


if __name__ == "__main__":
    main()
