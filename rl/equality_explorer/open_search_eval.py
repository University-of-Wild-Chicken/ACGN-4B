"""Matched-budget held-out open generation and uniform source-edit search."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import random
import sys
import threading
import time
from types import SimpleNamespace


ARMS = ("before", "after", "uniform", "control")
BUDGET, HORIZON = 8, 32
CLASSES = ("resolved", "accepted", "canonical_different", "command_rule_present",
           "command_rule_empty", "command_rule_empty_complete", "command_rule_empty_truncated")


def lines(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def classifications(draw):
    v = draw["verification"]
    if v.get("candidate_ast_sha256"):
        yield "resolved"
    if not v["accepted"]:
        return
    if not v.get("candidate_ast_sha256") or v.get("status")!="BOUNDED_EQUIVALENT" or v.get("rewarder_score")!=1:
        raise ValueError(f"Missing bounded evidence for {draw['id']}")
    yield "accepted"
    if v["canonical_equal"] is False:
        yield "canonical_different"
        if not isinstance(v.get("command_rules"),list):
            raise ValueError("Missing command-rule decision")
        if v["command_rules"]:
            yield "command_rule_present"
        else:
            yield "command_rule_empty"
            yield "command_rule_empty_truncated" if draw["truncated"] else "command_rule_empty_complete"


class Counts:
    def __init__(self):
        self.counts=Counter()
        self.status=Counter()
        self.inputs=set()
        self.draw_counts=Counter()
        self.distinct={k:set() for k in CLASSES}

    def add(self,row):
        v = row["verification"]
        self.counts["draws"]+=1
        self.counts["truncated"]+=int(row["truncated"] is True)
        self.counts["syntax_positive"]+=int(v.get("syntax_reward",0)>0)
        self.counts["typed"]+=int(v.get("typed") is True)
        self.counts["exact_verifier_cache_hits"]+=int(row["cache_hit"])
        self.counts["menu_edits_longer_than_open_budget"]+=int(
            row["arm"]=="uniform" and (row.get("replacement_tokens") or 0)>HORIZON)
        self.status[v["status"]]+=1
        self.inputs.add(row["input_key"])
        for k in classifications(row):
            self.draw_counts[k]+=1
            self.distinct[k].add((row["input_key"],v["candidate_ast_sha256"]))

    def report(self):
        return dict(inputs=len(self.inputs),**self.counts,verifier_statuses=dict(self.status),
                    outcomes={k:dict(draws=self.draw_counts[k],
                              distinct_input_candidate_asts=len(self.distinct[k]),
                              distinct_inputs=len({x[0] for x in self.distinct[k]})) for k in CLASSES})


def manifest(strict):
    report=json.loads((strict/"model/report.json").read_text())
    if report.get("complete") is not True:
        raise ValueError("Reference run incomplete")
    source=strict/"source"
    for name,want in report["code_sha256"].items():
        if digest(source/"rl/equality_explorer"/name)!=want:
            raise ValueError(f"Changed frozen reference code: {name}")
    receipt=json.loads((strict/"verifier-build-receipt.json").read_text())
    if receipt.get("novelty_gate")!="associative-idempotent-and-typed-carrier-v2":
        raise ValueError("Expected strict novelty verifier")
    for name,want in receipt["sha256"].items():
        path=Path(name) if Path(name).is_absolute() else source/name
        if digest(path)!=want: raise ValueError(f"Changed verifier input: {name}")
    data=strict/"data/examples.jsonl"
    if digest(data)!=report["dataset_sha256"]: raise ValueError("Changed dataset")
    return report,source,data


def run(args):
    strict=args.strict_run.resolve()
    report,source,data=manifest(strict)
    sys.path.insert(0,str(source))
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    if args.deterministic:
        torch.use_deterministic_algorithms(True)
    from rl.equality_explorer import train, vocab
    from rl.equality_explorer.policy import draw,menu_options
    from rl.equality_explorer.proposals import proposal_candidates
    from rl.equality_explorer.verifier import Verifier
    if Path(train.__file__).resolve()!=(source/"rl/equality_explorer/train.py").resolve():
        raise ValueError("Incorrect sampling package")
    conf=report["configuration"]
    _,test,census=train.load_records(data,conf["positions"])
    records=train.balanced_order(test,random.Random(train.stable_seed(conf["seed"],"heldout")))
    if len(records)!=649 or census!=report["dataset"] or [r.row["id"] for r in records[:32]]!=report["evaluation_ids"]:
        raise ValueError("Held-out cohort differs")
    if args.arm=="uniform":
        # menu_options only needs the model's maximum sequence length.
        model=SimpleNamespace(config=SimpleNamespace(positions=conf["positions"]))
        checkpoint_sha=None
    else:
        if not args.checkpoint or not args.checkpoint_sha256:
            raise ValueError("Open arms require a checkpoint and its expected SHA-256")
        checkpoint_sha=digest(args.checkpoint)
        if checkpoint_sha!=args.checkpoint_sha256: raise ValueError("Checkpoint hash mismatch")
        if args.arm=="before" and checkpoint_sha!=report["checkpoint_sha256"]:
            raise ValueError("Before arm must start from the strict final checkpoint")
        if str(torch.__version__)!=report["torch"] or torch.cuda.get_device_name()!=report["device"]:
            raise ValueError("GPU runtime differs from strict reference run")
        torch.set_num_threads(min(4,torch.get_num_threads()))
        model=train.load_policy(args.checkpoint,"cuda")
        if model.config.positions!=conf["positions"]: raise ValueError("Context width differs")
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    (out/"open_search_eval.py").write_bytes(Path(__file__).read_bytes())
    begun=time.monotonic()
    counts=defaultdict(Counts)
    jobs={}
    local=threading.local()
    workers=[]
    menu_census=Counter()
    def verify(key):
        if not hasattr(local,"verifier"):
            local.verifier=Verifier(conf["classes"],conf["source_root"],conf["timeout"])
            workers.append(local.verifier)
        return local.verifier.score(*key)
    def candidates(record):
        row=record.row
        seed=train.stable_seed(conf["seed"],"evaluation",row["id"],"uniform_menu" if args.arm=="uniform" else "open")
        if args.arm=="uniform":
            options,edits=menu_options(model,record.prompt,proposal_candidates(row["source"]))
            rng=random.Random(seed)
            eligible=[j for j,e in enumerate(edits) if len(e.replacement)-1<=HORIZON]
            menu_census["original_options"]+=len(options)
            menu_census["budget_eligible_options"]+=len(eligible)
            menu_census["empty_budget_eligible_inputs"]+=int(not eligible)
            metadata=dict(original_menu_size=len(options),budget_eligible_menu_size=len(eligible),
                          empty_budget_eligible_menu=not eligible)
            for j in (rng.choices(eligible,k=BUDGET) if eligible else [None]*BUDGET):
                if j is None: yield row["source"],False,0,metadata
                else: yield options[j],False,len(edits[j].replacement)-1,metadata
        else:
            torch.manual_seed(seed)
            for edit in draw(model,record.prompt,BUDGET,HORIZON,1.):
                truncated=edit.replacement[-1:]!=(vocab.EOS,)
                yield edit.render(record.prompt.source),truncated,len(edit.replacement)-int(not truncated),dict(
                    start=edit.start,end=edit.end,replacement_ids=edit.replacement)
    def consume(record, submissions, stream):
        r=record.row
        for i,(candidate,truncated,n,edit,future,hit) in enumerate(submissions,1):
            result=future.result() if future is not None else dict(status="EMPTY_MENU",accepted=False,
                reward=0,typed=False,syntax_reward=0,correctness_reward=0)
            entry=dict(arm=args.arm,id=r["id"],origin=r["origin"],group=r["group"],
                       input_key=record.input_key,context=r["context"],source=r["source"],draw=i,
                       candidate=candidate,truncated=truncated,replacement_tokens=n,
                       edit=edit,cache_hit=hit,verification=result)
            if args.arm=="uniform":
                entry["empty_budget_eligible_menu"]=edit["empty_budget_eligible_menu"]
                if entry["empty_budget_eligible_menu"] and result["status"]!="ALPHA_COPY":
                    raise ValueError("Empty-menu source passthrough did not yield an alpha-copy")
            entry["eligible_discovery"]="command_rule_empty" in classifications(entry)
            counts["all"].add(entry)
            counts[r["origin"]].add(entry)
            stream.write(json.dumps(entry,allow_nan=False)+"\n")
        stream.flush()
    pending=deque()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool,(out/"rollouts.jsonl").open("x") as stream,torch.no_grad():
            for i,record in enumerate(records,1):
                submissions=[]
                for candidate,truncated,n,edit in candidates(record):
                    hit=False
                    fut=None
                    if candidate is not None:
                        key=(record.row["context"],record.row["source"],candidate)
                        hit=key in jobs
                        if not hit:jobs[key]=pool.submit(verify,key)
                        fut=jobs[key]
                    submissions.append((candidate,truncated,n,edit,fut,hit))
                if len(submissions)!=BUDGET:raise ValueError("Incomplete draw group")
                pending.append((record,submissions))
                if len(pending)>=args.workers*4:consume(*pending.popleft(),stream)
                if i==1 or i%100==0: print(f"{args.arm} sampled {i}/{len(records)}",flush=True)
            while pending:consume(*pending.popleft(),stream)
    finally:
        for worker in workers:worker.close()
    if counts["all"].counts["draws"]!=len(records)*BUDGET:raise ValueError("Incomplete budget")
    ledger=out/"rollouts.jsonl"
    summary=dict(deterministic=torch.are_deterministic_algorithms_enabled(),complete=True,arm=args.arm,checkpoint_sha256=checkpoint_sha,seed=conf["seed"],
        dataset_sha256=report["dataset_sha256"],strict_report_sha256=digest(strict/"model/report.json"),
        strict_verifier_sha256=digest(strict/"verifier-build-receipt.json"),
        evaluator_sha256=digest(out/"open_search_eval.py"),ledger_sha256=digest(ledger),
        cohort_sha256=hashlib.sha256("\n".join(r.input_key for r in records).encode()).hexdigest(),
        samples=BUDGET,open_horizon=HORIZON,open_temperature=1.0,
        menu_census=dict(menu_census),uniform_replacement_content_limit=HORIZON,
        exact_verifier_calls=len(jobs),elapsed_seconds=time.monotonic()-begun,
        stats={k:v.report() for k,v in counts.items()})
    save(out/"report.json",summary)
    print(f"{args.arm} complete: {summary['stats']['all']['draws']} draws",flush=True)


def summarize(args):
    arm_dirs={k:getattr(args,k) for k in ARMS if getattr(args,k) is not None}
    reports={k:json.loads((p/"report.json").read_text()) for k,p in arm_dirs.items()}
    for a,r in reports.items():
        if r["arm"]!=a or r.get("complete") is not True or digest(arm_dirs[a]/"rollouts.jsonl")!=r["ledger_sha256"]:
            raise ValueError(f"Incomplete or altered arm {a}")
    for key in ("cohort_sha256","dataset_sha256","strict_verifier_sha256","samples","open_horizon","open_temperature","seed","evaluator_sha256"):
        if len({r[key] for r in reports.values()})!=1:raise ValueError(f"Incompatible arms for {key}")
    sets=defaultdict(lambda:defaultdict(lambda:defaultdict(set)))
    for a,p in arm_dirs.items():
        for d in lines(p/"rollouts.jsonl"):
            for cl in classifications(d):
                for origin in ("all",d["origin"]):
                    sets[origin][cl][a].add((d["input_key"],d["verification"]["candidate_ast_sha256"]))
    def overlap(a,b):
        return dict(both=len(a&b),left_only=len(a-b),right_only=len(b-a),union=len(a|b))
    outcomes={}
    for origin in ("all","alloy4fun","synthetic"):
        outcomes[origin]={}
        for cl in CLASSES:
            g=sets[origin][cl]
            comparisons={}
            for left,right in combinations(arm_dirs,2):
                a,b=g[left],g[right]
                comparisons[f"{left}_vs_{right}"]=dict(
                    input_candidate_asts=overlap(a,b),inputs=overlap({x[0] for x in a},{x[0] for x in b}))
            by_arm={a:dict(pairs=len(g[a]),inputs=len({k[0] for k in g[a]}),
                           exclusive_pairs=len(g[a]-set().union(*(g[b] for b in arm_dirs if b!=a))))
                    for a in arm_dirs}
            outcomes[origin][cl]=dict(by_arm=by_arm,pairwise=comparisons)
    if args.output.exists():raise FileExistsError(args.output)
    save(args.output,dict(complete=True,reports={a:r["ledger_sha256"] for a,r in reports.items()},
                          arms={a:r["stats"] for a,r in reports.items()},overlap=outcomes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    ev=sub.add_parser("run")
    ev.add_argument("--arm",choices=ARMS,required=True)
    ev.add_argument("--strict-run",type=Path,required=True)
    ev.add_argument("--output",type=Path,required=True)
    ev.add_argument("--checkpoint",type=Path)
    ev.add_argument("--checkpoint-sha256")
    ev.add_argument("--deterministic", action="store_true", help="Use deterministic PyTorch algorithms for paired sampling")
    ev.add_argument("--workers",type=int,choices=(1,2,3),default=2)
    compare=sub.add_parser("summarize")
    for arm in ARMS:compare.add_argument("--"+arm,type=Path,required=arm!="control")
    compare.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    (run if args.cmd=="run" else summarize)(args)


if __name__=="__main__":
    main()
