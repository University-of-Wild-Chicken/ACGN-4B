"""Audit a discovery experiment's four matched-budget arms using independent larger-scope SAT."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading

from . import transfer_check
from .data import alpha_key
from .transfer_holdout import encode, read_rows, sha
from .vocab import lex


ARMS = ("uniform", "before", "after", "control")
HEX = re.compile(r"[0-9a-f]{64}")


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validate_accepted(v):
    if not (v["status"] == "BOUNDED_EQUIVALENT" and v["accepted"] is True and v["typed"] is True
            and v["positive_sat"] is True and v["negative_sat"] is True and v["counterexample"] is False
            and v["rewarder_score"] == 1 and v["correctness_reward"] == 1 and v["solver"] == "sat4j"
            and (v["scope"], v["bitwidth"], v["maxseq"]) == (3, 3, 3)
            and isinstance(v["command_rules"], list) and isinstance(v["canonical_equal"], bool)):
        raise ValueError(f"Missing or contradictory scope-3 evidence: {v}")
    if not all(HEX.fullmatch(v[k]) for k in ("source_ast_sha256", "candidate_ast_sha256",
                                           "source_canonical", "candidate_canonical")):
        raise ValueError("Missing AST or CanDis digest")
    if (v["source_ast_sha256"] == v["candidate_ast_sha256"] or
        (v["source_canonical"] == v["candidate_canonical"]) != v["canonical_equal"]):
        raise ValueError("Inconsistent strict-novelty evidence")


def read_arm(run, arm, strict):
    directory = run / "eval" / arm
    report = json.loads((directory / "report.json").read_text())
    ledger = directory / "rollouts.jsonl"
    data = strict / "data/examples.jsonl"
    protocol = json.loads((run / "protocol.json").read_text())
    if (report.get("complete") is not True or report["arm"] != arm or
        report["ledger_sha256"] != sha(ledger) or report["dataset_sha256"] != sha(data) or
        report["strict_verifier_sha256"] != sha(strict / "verifier-build-receipt.json") or
        protocol["verifier_receipt_sha256"] != report["strict_verifier_sha256"]):
        raise ValueError(f"Incomplete or unbound arm {arm}")
    examples = {r["id"]: r for r in read_rows(data) if r["split"] == "test"}
    slots = defaultdict(set)
    selected = {}
    status = Counter()
    prompts = {}
    for r in read_rows(ledger):
        inp, ordinal = r["input_key"], r["draw"]
        if r["arm"] != arm or ordinal in slots[inp] or not 1 <= ordinal <= 8:
            raise ValueError("Duplicate or invalid proposal slot")
        if inp not in prompts:
            ex = examples[r["id"]]
            if any(ex[k] != r[k] for k in ("context", "source", "group", "origin")):
                raise ValueError("Unbound input or provenance")
            if digest(alpha_key(r["context"] + " " + r["source"])) != inp:
                raise ValueError("Wrong contextual input key")
            prompts[inp] = (r["id"], r["origin"], r["group"], r["context"], r["source"])
        if prompts[inp] != (r["id"], r["origin"], r["group"], r["context"], r["source"]):
            raise ValueError("Different source or origin within same input")
        slots[inp].add(ordinal)
        v = r["verification"]
        status[v["status"]] += 1
        if arm == "uniform" and (r["replacement_tokens"] or 0) > 32:
            raise ValueError("Uniform-menu draw exceeds matched maximum replacement length")
        if v["accepted"]:
            validate_accepted(v)
            unseen = v["canonical_equal"] is False and not v["command_rules"]
            if not isinstance(r["eligible_discovery"], bool) or r["eligible_discovery"] != unseen:
                raise ValueError("Independent novelty classification disagrees")
            key = (r["context"], r["source"], r["candidate"])
            pair = selected.setdefault(key, dict(id=digest(encode(key)), context=key[0], source=key[1],
                                   candidate=key[2], draws=[], evidence={k:v[k] for k in
                                   ("source_ast_sha256", "candidate_ast_sha256", "source_canonical",
                                    "candidate_canonical", "canonical_equal", "command_rules", "carrier_bounds")},
                                   unrecognized=unseen))
            if v["source_ast_sha256"] != pair["evidence"]["source_ast_sha256"] or unseen != pair["unrecognized"]:
                raise ValueError("Repeated exact candidate disagrees")
            pair["draws"].append(dict(input=inp,row=r["id"],origin=r["origin"],group=r["group"],
                                      ordinal=ordinal,truncated=r["truncated"]))
        elif r["eligible_discovery"]:
            raise ValueError("Rejected draw classed as a discovery")
    if (len(slots)!=649 or any(len(idx)!=8 for idx in slots.values()) or
        digest("\n".join(slots)) != report["cohort_sha256"] or sum(status.values()) != 5192):
        raise ValueError("Expected complete matched 649 by 8 cohort")
    return report, list(selected.values()), status


def normalized_source(row):
    # A fixed simultaneous renaming of context declarations shared by both endpoints.
    # Local binders absent from the context retain their own namespace; Java keys use
    # resolved binder identities, so lexical shadowing or name choices cannot capture them.
    counter = Counter()
    mapping = {}
    tokens = list(lex(row["context"]))
    for token in tokens:
        if re.fullmatch(r"[SFV][0-9]+", token) and token not in mapping:
            prefix = token[0]
            mapping[token] = f"Alpha{prefix}{counter[prefix]}"
            counter[prefix] += 1
    remap = lambda xs: " ".join(mapping.get(t,t) for t in xs)
    return dict(alpha_context=remap(tokens), alpha_source=remap(lex(row["source"])),
                alpha_candidate=remap(lex(row["candidate"])))


def shapes(rows, tmp, release):
    here = Path(__file__).parent
    cmd = ["javac", "--release", "17", "-proc:none", "-cp", str(release/"lib/*"), "-d", str(tmp),
           str(here/"DiscoveryShape.java"), str(here/"FormulaShape.java")]
    subprocess.run(cmd, check=True)
    cp = os.pathsep.join((str(tmp), str(release/"lib/*")))
    inputs = []
    for r in rows:
        fields = normalized_source(r)
        r["alpha_context_sha256"] = digest(fields["alpha_context"])
        inputs.append(json.dumps(dict(id=r["id"], context=r["context"], source=r["source"],
                                      candidate=r["candidate"], **fields)))
    done = subprocess.run(["java", "-Xmx768m", "-XX:ActiveProcessorCount=2", "-cp", cp, "explorer.DiscoveryShape"],
                          input="\n".join(inputs)+"\n" if inputs else "", text=True,
                          capture_output=True, timeout=max(60,len(rows)//10), check=True)
    shapes_by_id = {v["id"]:v for v in map(json.loads, done.stdout.splitlines())}
    if len(shapes_by_id) != len(rows):
        raise ValueError("Incomplete AST audit")
    for row in rows:
        obs = shapes_by_id[row["id"]]
        if any(obs[k] != row["evidence"][k] for k in ("source_ast_sha256","candidate_ast_sha256")):
            raise ValueError("Parser replay disagrees with the training oracle")
        row["shape"] = obs


def native_status(checks):
    if [r["scope"] for r in checks] != [4,5] or any(r["bitwidth"]!=4 for r in checks):
        raise ValueError("Unexpected replay bounds")
    for r in checks:
        if r["status"]=="BOUNDED_EQUIVALENT" and not (r["positive_sat"] is True and r["negative_sat"] is True
                                                      and r["counterexample"] is False and r["solver"]=="sat4j"):
            raise ValueError("Contradictory larger-scope evidence")
    return all(r["status"]=="BOUNDED_EQUIVALENT" for r in checks)


def prior_checks(directories, replay_identity):
    cache, lineage = {}, {}
    for path in directories:
        summary_file = path / "summary.json"
        s = json.loads(summary_file.read_text())
        if not s["complete"] or s["replay_identity"]!=replay_identity:
            raise ValueError(f"Different replay tool in {path}")
        ledger = path / "results.jsonl"
        file_hash = sha(ledger)
        if s["artifact_sha256"]["results.jsonl"]!=file_hash:
            raise ValueError(f"Replay ledger changed: {ledger}")
        lineage[str(ledger)] = file_hash
        for r in read_rows(ledger):
            checks = r["checks"]
            native_status(checks)
            if any(c["status"] in {"ERROR","TIMEOUT"} for c in checks):
                continue
            key = (r["context"],r["source"],r["candidate"])
            if key in cache and cache[key][0] != checks:
                raise ValueError("Prior native replays disagree for an identical string triple")
            cache[key] = (checks,file_hash)
    return cache,lineage


def measures(pairs):
    counts = Counter()
    groups = defaultdict(set)
    orientations = defaultdict(set)
    for row, draws in pairs:
        evidence, shape = row["evidence"], row["shape"]
        a,b = evidence["source_ast_sha256"],evidence["candidate_ast_sha256"]
        context = digest(row["context"])
        alpha_context = row["alpha_context_sha256"]
        aa,bb=shape["alpha_source_ast"],shape["alpha_candidate_ast"]
        key=(context,*sorted((a,b)))
        orientations[key].add((a,b))
        groups["exact_triples"].add(row["id"])
        groups["directed_in_exact_context"].add((context,a,b))
        groups["unordered_in_exact_context"].add(key)
        groups["unordered_in_alpha_context"].add((alpha_context,*sorted((aa,bb))))
        for d in draws:
            counts["draws"]+=1
            groups["directed_input_candidate_asts"].add((d["input"],b))
            groups["input_keys"].add(d["input"])
            if not shape["top_level_identity_extension"]:
                groups["directed_without_one_operand_padding"].add((d["input"],b))
            if shape["source_embedded_in_candidate"]:
                groups["source_embedded"].add((d["input"],b))
    result={k:len(groups[k]) for k in ("input_keys","directed_input_candidate_asts","exact_triples",
            "directed_in_exact_context","unordered_in_exact_context","unordered_in_alpha_context",
            "directed_without_one_operand_padding","source_embedded")}
    return dict(draws=counts["draws"],both_directions_in_same_context=sum(len(v)==2 for v in orientations.values()),**result)


def audit(args):
    run,arm,release=args.run.resolve(),args.arm,args.source_root.resolve()
    strict=Path(json.loads((run/"protocol.json").read_text())["parent_run"])
    report,rows,scope3_statuses=read_arm(run,arm,strict)
    out=run/"audit"/arm
    out.mkdir(exist_ok=False,parents=True)
    here=Path(__file__).parent
    replay_identity={p.name:sha(p) for p in [here/"TransferCheck.java",here/"transfer_check.py",
                                      *sorted((release/"lib").glob("*.jar"))]}
    cache,lineage=prior_checks(args.reuse,replay_identity)
    with tempfile.TemporaryDirectory(dir=out,prefix="java-") as work:
        tmp=Path(work)
        shapes(rows,tmp,release)
        cmd=transfer_check.build(tmp,release)
        local=threading.local()
        workers=[]
        def verify(row):
            triple=row["context"],row["source"],row["candidate"]
            if triple in cache:
                return cache[triple]
            if not hasattr(local,"worker"):
                local.worker=transfer_check.Worker(cmd,args.timeout)
                workers.append(local.worker)
            return local.worker.check(row)["checks"],None
        try:
            with ThreadPoolExecutor(args.workers) as pool,(out/"results.jsonl").open("x") as stream:
                for row,(checks,cached) in zip(rows,pool.map(verify,rows)):
                    row.update(checks=checks,all_bounds=native_status(checks),cache_ledger_sha256=cached)
                    stream.write(encode(row)+"\n")
        finally:
            for w in workers:w.close()
    stats={}
    for origin in ("all","alloy4fun","synthetic"):
        stats[origin]={}
        for label,eligible in (("scope3",lambda r:True),
                               ("scope3_unrecognized",lambda r:r["unrecognized"]),
                               ("all_bounds",lambda r:r["all_bounds"]),
                               ("all_bounds_unrecognized",lambda r:r["all_bounds"] and r["unrecognized"])):
            subset=[(r,[d for d in r["draws"] if origin=="all" or d["origin"]==origin]) for r in rows if eligible(r)]
            subset=[(r,ds) for r,ds in subset if ds]
            stats[origin][label]=measures(subset)
            complete=[(r,[d for d in ds if d["truncated"] is False]) for r,ds in subset]
            stats[origin][label+"_eos_or_menu"]=measures([(r,ds) for r,ds in complete if ds])
    if stats["all"]["scope3"]["directed_input_candidate_asts"] != report["stats"]["all"]["outcomes"]["accepted"]["distinct_input_candidate_asts"]:
        raise ValueError("Directed count differs from scope3 arm report")
    if stats["all"]["scope3_unrecognized"]["directed_input_candidate_asts"] != report["stats"]["all"]["outcomes"]["command_rule_empty"]["distinct_input_candidate_asts"]:
        raise ValueError("Directed discovery count differs from scope3 arm report")
    counts={str(s):dict(Counter(c["status"] for r in rows for c in r["checks"] if c["scope"]==s)) for s in (4,5)}
    summary=dict(complete=True,arm=arm,stats=stats,scope3_statuses=scope3_statuses,scopes=[4,5],bitwidth=4,
        reused_exact=sum(bool(r["cache_ledger_sha256"]) for r in rows),scope_checks=counts,cache_ledgers=lineage,
        checkpoint_sha256=report["checkpoint_sha256"],cohort_sha256=report["cohort_sha256"],
        dataset_sha256=report["dataset_sha256"],strict_verifier_sha256=report["strict_verifier_sha256"],
        scope3_ledger_sha256=report["ledger_sha256"],eval_report_sha256=sha(run/"eval"/arm/"report.json"),
        artifact_sha256={"results.jsonl":sha(out/"results.jsonl")},replay_identity=replay_identity,
        audit_code={p.name:sha(p) for p in [Path(__file__),here/"DiscoveryShape.java",here/"FormulaShape.java",
                                 here/"data.py",here/"vocab.py",here/"transfer_holdout.py"]})
    (out/"summary.json").write_text(json.dumps(summary,sort_keys=True,indent=2)+"\n")
    print(encode({k:stats["all"][k]["directed_input_candidate_asts"] for k in
                  ("scope3","scope3_unrecognized","all_bounds","all_bounds_unrecognized")}), flush=True)


def compare(run):
    sets,inputs={},{}
    env={}
    examples=[]
    inputs_by_arm={}
    for arm in ARMS:
        root=run/"audit"/arm
        s=json.loads((root/"summary.json").read_text())
        if s["artifact_sha256"]["results.jsonl"]!=sha(root/"results.jsonl"):
            raise ValueError("Arm audit content changed")
        for k in ("cohort_sha256","strict_verifier_sha256","dataset_sha256","replay_identity","audit_code"):
            if env.setdefault(k,s[k])!=s[k]:raise ValueError(f"Arms differ on {k}")
        found=set()
        arm_examples={}
        for r in read_rows(root/"results.jsonl"):
            if not (r["all_bounds"] and r["unrecognized"]):
                continue
            for d in r["draws"]:
                key=(d["input"],r["evidence"]["candidate_ast_sha256"])
                found.add(key)
                arm_examples.setdefault(key, r)
        sets[arm]=found
        inputs[arm]={k[0] for k in found}
        inputs_by_arm[arm]=arm_examples
    overlaps={}
    for left,right in itertools.combinations(ARMS,2):
        overlap=lambda a,b:dict(shared=len(a&b),left_only=len(a-b),right_only=len(b-a),union=len(a|b))
        overlaps[f"{left}_vs_{right}"]=dict(pairs=overlap(sets[left],sets[right]), inputs=overlap(inputs[left],inputs[right]))
    for arm in ARMS:
        other=set().union(*(sets[a] for a in ARMS if a!=arm))
        for key,r in inputs_by_arm[arm].items():
            examples.append(dict(arm=arm,input=key[0],candidate_ast=key[1],origin=r["draws"][0]["origin"],
                                 group=r["draws"][0]["group"],pair_id=r["id"],source=r["source"],candidate=r["candidate"],
                                 context=r["context"],exclusive=key not in other,padding=r["shape"]["top_level_identity_extension"]))
    output=run/"audit"
    with (output/"discoveries.jsonl").open("x") as stream:
        for ex in sorted(examples,key=lambda r:(r["arm"],r["origin"],r["input"],r["candidate_ast"])):
            stream.write(encode(ex)+"\n")
    result=dict(complete=True,overlap=overlaps,exclusive_pairs={a:len(sets[a]-set().union(*(sets[b] for b in ARMS if b!=a))) for a in ARMS},
                arm_reports={a:sha(output/a/"summary.json") for a in ARMS},catalog_sha256=sha(output/"discoveries.jsonl"))
    (output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    sub=p.add_subparsers(dest="command",required=True)
    replay=sub.add_parser("arm")
    replay.add_argument("--arm",required=True,choices=ARMS)
    replay.add_argument("--source-root",required=True,type=Path)
    replay.add_argument("--reuse",type=Path,nargs="*",default=[])
    replay.add_argument("--workers",type=int,default=2)
    replay.add_argument("--timeout",type=float,default=30)
    sub.add_parser("compare")
    args=p.parse_args()
    if args.command=="compare":compare(args.run.resolve())
    else:audit(args)


if __name__=="__main__":main()
