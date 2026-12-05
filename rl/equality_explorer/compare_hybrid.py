"""Compare two causal mutation branches to the same inputs under full-menu uniform search."""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

from .mutation_membership import proven_outside, root_support
from .exclusion_mutation import digest, write_json
from .train_mined import rows


def grouped(path, ids):
    by_key={k:[] for k in ids}
    for d in rows(path):
        key=d["input_key"]
        if key in ids:
            if d["id"]!=ids[key] or d["ordinal"]!=len(by_key[key])+1:
                raise ValueError("Draw identity or sequence differs from the cohort")
            by_key[key].append(d)
    return by_key


def arm_metrics(by_key, root_keys):
    counts=Counter()
    pairs=set()
    hits=set()
    per_cutoff={n:set() for n in (1,8,16,32)}
    categories=defaultdict(Counter)
    possible=set()
    outside=set()
    per_input={}
    for key,ds in by_key.items():
        seen=set();found=set()
        for d in ds:
            pos=d.get("allocated_slot",d["ordinal"]);dst=d["normalized_candidate"]
            blocked=(dst in found)
            if (d["exclude_body"] and not d["discovery"])!=blocked:raise ValueError("Found-only exclusion mismatch")
            if d.get("prior_find_count",len(found))!=len(found):raise ValueError("Divergent causal find count")
            typed=d["typed"] is True
            repeated=typed and dst in seen
            counts.update(draws=1,typed=int(typed),typed_repeats=int(repeated))
            if typed:seen.add(dst)
            c=categories[d.get("stage","uniform")];c.update(draws=1,typed=int(typed),typed_repeats=int(repeated),
                                                            discoveries=int(d["discovery"]),blocked=int(blocked))
            if d.get("possible_discovery"):possible.add((key,dst))
            if not d["discovery"]:continue
            if blocked:raise ValueError("Second credit for the same normalized rewrite")
            found.add(dst);pairs.add((key,dst));hits.add(key)
            if proven_outside(dst, root_keys[key]):
                outside.add((key,dst));c["outside_root_menu"]+=1
            for limit in per_cutoff:
                if pos<=limit:per_cutoff[limit].add((key,dst))
        per_input[key]=len(found)
    result=dict(inputs=len(by_key),**counts,typed_rate=counts["typed"]/counts["draws"] if counts["draws"] else None,
                typed_repeat_rate=counts["typed_repeats"]/counts["typed"] if counts["typed"] else None,
                allocated_slots=32*len(by_key),unused_slots=32*len(by_key)-counts["draws"],
                distinct=len(pairs),hits=len(hits),hit_rate=len(hits)/len(by_key),verified_ood=len(outside),
                possible_additional_pairs=len(possible-pairs),stage_counts=categories,
                at={n:dict(hits=len({k for k,_ in ps}),discoveries=len(ps)) for n,ps in per_cutoff.items()})
    return result,pairs,per_input


def compare(folder,schedule,menu_index,uniform_scored):
    binding=json.loads((folder/"protocol.json").read_bytes())
    if digest(schedule)!=binding["schedule_sha256"] or digest(menu_index)!=binding["root_menu_sha256"]:
        raise ValueError("Cohort or source menu differs from the evaluated study")
    cohort=list(rows(schedule))[:binding["inputs"]]
    ids={r["input_key"]:r["id"] for r in cohort}
    if len(ids)!=binding["inputs"]:raise ValueError("Wrong input count")
    roots={r["input_key"]:root_support(r) for r in rows(menu_index) if r["input_key"] in ids}
    ledgers={};hashes={};summaries={};pairs={};counts={}
    for arm in ("hybrid","always_root","uniform32"):
        path=(folder/arm/"draws.jsonl") if arm!="uniform32" else uniform_scored
        declared=json.loads((path.parent/"summary.json").read_bytes())
        hashes[arm]=digest(path)
        if not declared["complete"] or hashes[arm]!=declared["draws_sha256"]:raise ValueError("Incomplete or changed arm")
        ledgers[arm]=grouped(path,ids)
        summaries[arm],pairs[arm],counts[arm]=arm_metrics(ledgers[arm],roots)
        if arm!="uniform32" and (declared["distinct_verified"]!=summaries[arm]["distinct"]
                                 or declared["protocol_sha256"]!=digest(folder/"protocol.json")):
            raise ValueError("Hybrid raw replay differs from its reported count or run binding")
    pivot_inputs=set()
    for key,ds in ledgers["hybrid"].items():
        control=ledgers["always_root"][key]
        prefix=[d for d in ds if d["allocated_slot"]<=16]
        other=[d for d in control if d["allocated_slot"]<=16]
        if any({k:v for k,v in x.items() if k!="arm"}!={k:v for k,v in y.items() if k!="arm"}
               for x,y in zip(prefix,other,strict=True)):
            raise ValueError("Paired branches disagree before their stage-three fork")
        pivots={d["allocated_slot"]:d for d in prefix if d["stage"]=="model_replay" and d["discovery"]
                and proven_outside(d["normalized_candidate"], roots[key])}
        if pivots:pivot_inputs.add(key)
        elif [d["candidate"] for d in ds]!=[d["candidate"] for d in control]:
            raise ValueError("Different proposals for branches that always select the root")
        for d in ds:
            if d["stage"]=="local_pivot":
                parent=pivots[d["parent_slot"]]
                if (d["parent_key"],d["parent_candidate"])!=(parent["normalized_candidate"],parent["candidate"]):
                    raise ValueError("Mutation parent did not satisfy the pivot rule")
        baseline8=[d for d in ledgers["uniform32"][key] if d["ordinal"]<=8]
        if [d["candidate"] for d in prefix if d["stage"]=="uniform_replay"]!=[d["candidate"] for d in baseline8]:
            raise ValueError("Stage 1 differs from full-menu uniform @8")
    paired={}
    for a,b in combinations(ledgers,2):
        aa,bb=pairs[a],pairs[b]
        ac,bc=counts[a],counts[b]
        paired[f"{a}-vs-{b}"]=dict(rewrites_both=len(aa&bb),rewrites_first_only=len(aa-bb),rewrites_second_only=len(bb-aa),
                                    inputs_first_only=sum(bool(ac[k]) and not bc[k] for k in ids),
                                    inputs_second_only=sum(bool(bc[k]) and not ac[k] for k in ids),
                                    inputs_with_more_first=sum(ac[k]>bc[k] for k in ids),
                                    inputs_with_more_second=sum(ac[k]<bc[k] for k in ids))
    return dict(complete=True,inputs=len(ids),arms=summaries,paired=paired,
                eligible_pivot_inputs=len(pivot_inputs),
                pivot_cohort={arm:dict(hits=sum(counts[arm][k]>0 for k in pivot_inputs),
                                       distinct=sum(counts[arm][k] for k in pivot_inputs),
                                       stage3_discoveries=sum(bool(d["discovery"]) for k in pivot_inputs
                                           for d in ledgers[arm][k] if d.get("allocated_slot",d["ordinal"])>16))
                              for arm in ledgers},ledger_sha256=hashes,protocol_sha256=digest(folder/"protocol.json"),
                comparison_sha256=digest(Path(__file__)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","schedule","menu-index","uniform-scored"):p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    result=compare(args.folder,args.schedule,args.menu_index,args.uniform_scored)
    write_json(args.folder/"comparison.json",result)
    print(json.dumps({k:(v["hits"],v["distinct"],v["verified_ood"]) for k,v in result["arms"].items()}))


if __name__=="__main__":main()
