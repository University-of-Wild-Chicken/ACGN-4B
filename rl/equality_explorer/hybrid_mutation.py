"""Replay eight root mutations and eight model proposals, then sample sixteen local mutations."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import random

from .mutation_membership import normalize_menu, proven_outside, root_support
from . import transfer_check
from .exclusion_mutation import digest, mutation_menu, write_json
from .exclusion_oracle import ExclusionOracle, summarize
from .qlora_oracle import heldout_records, verify_build
from .rewrite_normalizer import RewriteNormalizer
from .score_exclusion import build_references, checked_native
from .train import stable_seed
from .train_mined import rows
from .verifier import Verifier


ARMS = ("hybrid", "always_root")


def input_prefix(path, records, count, *, allow_empty=False):
    indexed = {r["input_key"]: [] for r in records}
    ids = {r["input_key"]: r["id"] for r in records}
    for d in rows(path):
        key = d["input_key"]
        if key not in indexed or d["ordinal"] > count:
            continue
        if d["id"] != ids[key] or d["ordinal"] != len(indexed[key]) + 1:
            raise ValueError("Replay input identity or ordinal changed")
        # Only proposal identity, text, RNG, and local index cross the replay boundary.
        indexed[key].append({k:d[k] for k in ("ordinal", "seed", "candidate")})
    if any(len(v) != count and not (allow_empty and not v) for v in indexed.values()):
        raise ValueError(f"Incomplete {count}-draw prefix in {path}")
    return indexed


def keyed_menu(record, pivot, normalizer, verifier):
    options = mutation_menu(record["context"], pivot)
    keys, _ = normalize_menu(options, record["context"], normalizer.normalize,
                             lambda candidate: verifier.score(record["context"], record["source"], candidate))
    return options, keys


def evaluate_input(record, ref, root, initial, middle, normalizer, verifier, semantic, larger, seed):
    key = record["input_key"]
    cached_pools = {}
    support = root_support(root)

    @lru_cache(maxsize=None)
    def native(text):
        return checked_native(verifier, record, text, semantic)

    @lru_cache(maxsize=None)
    def transfer(text):
        request = {**record, "candidate":text}
        result = larger.check(request)["checks"]
        if any(r["status"] in ("ERROR", "TIMEOUT") for r in result):
            result = larger.check(request)["checks"]
        return result

    if bool(root["uniform32"]) != bool(initial):
        raise ValueError("Unexpected missing root-prefix proposals")
    evidence = {}
    for arm in ARMS:
        oracle = ExclusionOracle([record], {key:ref}, lambda row,s:native(s), normalizer.normalize,
                                  lambda row,s:transfer(s), budget=32)
        found = oracle.histories[key].found
        pivots = []
        cursor = 0
        result = []
        unused = []
        for slot in range(1, 33):
            parent_key, parent_text, parent_slot = ref["source"], record["source"], 0
            eligible = None
            origin = None
            if slot <= 8:
                stage = "uniform_replay"
                if not initial:
                    unused.append(dict(allocated_slot=slot, stage=stage, reason="empty_root_menu"))
                    continue
                origin = initial[slot-1]
            elif slot <= 16:
                stage = "model_replay"
                origin = middle[slot-9]
            else:
                stage = "local_root"
                choice = None
                if arm == "hybrid" and pivots:
                    # Scan from the next round-robin position. A pool without
                    # remaining candidates can never regain any as finds accumulate.
                    for offset in range(len(pivots)):
                        pos = (cursor+offset) % len(pivots)
                        parent = pivots[pos]
                        dst, body, at = parent
                        if dst not in cached_pools:
                            cached_pools[dst] = keyed_menu(record, body, normalizer, verifier)
                        opts, keys = cached_pools[dst]
                        avail = [t for t in opts if keys[t] not in found]
                        if avail:
                            stage = "local_pivot"
                            parent_key, parent_text, parent_slot = parent
                            choice = (avail, keys)
                            cursor = (pos+1) % len(pivots)
                            break
                if choice is None:
                    keys = root["keys"]
                    choice = ([t for t in root["uniform32"] if keys[t] not in found], keys)
                avail, keys = choice
                eligible = len(avail)
                if not avail:
                    unused.append(dict(allocated_slot=slot, stage=stage, reason="empty_remaining_menus"))
                    continue
                # Same root/pivot, slot and input receive the same random stream in
                # every branch, even if earlier branches consumed different menus.
                stream = stable_seed(seed, "hybrid-stage3-v1", key, slot, parent_key)
                candidate = random.Random(stream).choice(avail)
                if keys[candidate] in found:
                    raise ValueError("Mutation proposed a previously found normalized class")
            if origin is not None:
                stream, candidate = origin["seed"], origin["candidate"]
            raw = dict(id=record["id"],input_key=key,seed=stream,ordinal=len(result)+1,candidate=candidate)
            prior_count = len(found)
            ack = oracle.score(raw)
            excluded = ack["exclude_body"] and not ack["discovery"]
            if origin is None and (excluded or ack["normalized_candidate"] != keys[candidate]):
                raise ValueError("Finite-menu exclusion and native verifier disagree")
            outside = bool(ack["typed"] and proven_outside(ack["normalized_candidate"], support))
            if ack["discovery"] and stage == "model_replay" and outside:
                pivots.append((ack["normalized_candidate"],candidate,slot))
            ack.update(allocated_slot=slot, arm=arm, stage=stage, original_root_key=ref["source"],
                       prior_find_count=prior_count, outside_root_menu=outside, blocked_replay=bool(excluded),
                       replay_ordinal=origin["ordinal"] if origin else None, parent_key=parent_key,
                       parent_candidate=parent_text, parent_slot=parent_slot, eligible_before_draw=eligible)
            result.append(ack)
        evidence[arm] = dict(draws=result,unused=unused,pivots=[dict(key=x[0],candidate=x[1],slot=x[2]) for x in pivots])
    for a,b in zip(evidence["hybrid"]["draws"][:len(initial)+len(middle)],
                   evidence["always_root"]["draws"][:len(initial)+len(middle)],strict=True):
        if {k:v for k,v in a.items() if k!="arm"} != {k:v for k,v in b.items() if k!="arm"}:
            raise ValueError("Paired first-16 proposals differ")
    return dict(input_key=key,id=record["id"],arms=evidence)


def record_results(folder, records, binding):
    for arm in ARMS:
        dest = folder/arm
        dest.mkdir(exist_ok=True)
        all_draws = dest/"draws.jsonl"
        unused = dest/"unused.jsonl"
        stage_counts = defaultdict(Counter)
        stages = (8,16,32)
        first = {}
        by_stage = defaultdict(set)
        stage_ood = defaultdict(set)
        counts = Counter()
        with all_draws.with_suffix(".partial").open("w") as ledger, unused.with_suffix(".partial").open("w") as gaps:
            for r in records:
                key = r["input_key"]
                record = json.loads((folder/"per_input"/(key+".json")).read_bytes())
                assert (record["id"],record["input_key"])==(r["id"],key)
                data = record["arms"][arm]
                counts["inputs_with_eligible_model_pivot"] += bool(data["pivots"])
                draws = data["draws"]; holes = data["unused"]
                assert sorted([a["allocated_slot"] for a in draws]+[h["allocated_slot"] for h in holes])==list(range(1,33))
                counts["unused_slots"] += len(holes)
                for h in holes:
                    print(json.dumps(dict(id=r["id"],input_key=key,**h)),file=gaps)
                for d in draws:
                    print(json.dumps(d,allow_nan=False),file=ledger)
                    stage=d["stage"];pos=d["allocated_slot"];s=stage_counts[stage]
                    s.update(draws=1,typed=int(d["typed"]),blocked_replay=int(d["blocked_replay"]),
                             discoveries=int(d["discovery"]),ood_discoveries=int(d["discovery"] and d["outside_root_menu"]))
                    if d["discovery"]:
                        first.setdefault(key,pos)
                        for cutoff in stages:
                            if pos<=cutoff:
                                by_stage[cutoff].add((key,d["normalized_candidate"]))
                                if d["outside_root_menu"]:stage_ood[cutoff].add((key,d["normalized_candidate"]))
        all_draws.with_suffix(".partial").replace(all_draws)
        unused.with_suffix(".partial").replace(unused)
        summary = summarize(records,rows(all_draws),32)
        summary.update(arm=arm, protocol_sha256=binding, draws_sha256=digest(all_draws),unused_sha256=digest(unused),
                       allocated_slots=32*len(records), stage_counts=dict(stage_counts), hybrid_counts=counts,
                       allocated_cutoffs={str(k):dict(hits=sum(x<=k for x in first.values()),distinct=len(by_stage[k]),
                                                  outside_root_menu=len(stage_ood[k])) for k in stages})
        write_json(dest/"summary.json",summary)
        print(arm,summary["allocated_cutoffs"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","schedule","root-index","uniform-draws","model-draws","data","normalizer","classes","release"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--normalizer-runtime",type=Path)
    p.add_argument("--semantic-classes",type=Path)
    p.add_argument("--inputs",type=int,required=True)
    p.add_argument("--seed",type=int,default=7493)
    args=p.parse_args()
    folder=args.output
    (folder/"per_input").mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock=stack.enter_context((folder/"writer.lock").open("a"));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=dict(inputs=args.inputs,seed=args.seed,source_sha256=digest(Path(__file__)),
                      schedule_sha256=digest(args.schedule),root_menu_sha256=digest(args.root_index),
                      model_replay_sha256=digest(args.model_draws),uniform_replay_sha256=digest(args.uniform_draws),
                      data_sha256=digest(args.data),normalizer_build_sha256=digest(args.normalizer/"build.json"),
                      verifier_sha256=digest(args.classes/"explorer/EqualityVerifier.class"),
                      runtime_sha256=digest(args.normalizer_runtime) if args.normalizer_runtime else None,
                      semantics_sha256=digest(args.semantic_classes/"explorer/SemanticVerifier.class") if args.semantic_classes else None,
                      version="8_root_replay_8_model_replay_16_causal_pivot_or_root_v1")
        bound=folder/"protocol.json"
        if bound.exists() and json.loads(bound.read_bytes())!=protocol:raise ValueError("Hybrid run configuration changed")
        write_json(bound,protocol)
        verify_build(args.classes, args.normalizer, args.release)
        records=heldout_records(args.data,args.inputs,args.seed)
        schedule=list(rows(args.schedule))
        if len(schedule)<args.inputs or any(any(s[k]!=v for k,v in r.items()) for r,s in zip(records,schedule)):
            raise ValueError("Schedule differs from the registered held-out predicates")
        roots={r["input_key"]:r for r in rows(args.root_index)}
        initial=input_prefix(args.uniform_draws,records,8,allow_empty=True)
        middle=input_prefix(args.model_draws,records,8)
        factory=RewriteNormalizer
        if args.normalizer_runtime:
            spec=importlib.util.spec_from_file_location("hybrid_native_normalizer",args.normalizer_runtime)
            runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime);factory=runtime.bind()
        norm=stack.enter_context(factory(args.normalizer,args.release))
        strict=stack.enter_context(Verifier(args.classes,args.release,60))
        build=folder/"transfer-classes";build.mkdir(exist_ok=True)
        larger=transfer_check.Worker(transfer_check.build(build,args.release),60);stack.callback(larger.close)
        refs=build_references(records,args.data,norm)
        write_json(folder/"references.json",refs)
        for i,r in enumerate(records,1):
            k=r["input_key"];dest=folder/"per_input"/(k+".json")
            if not dest.exists():
                if (roots[k]["id"],roots[k]["input_key"])!=(r["id"],k):raise ValueError("Incorrect mutation index")
                e=evaluate_input(r,refs[k],roots[k],initial[k],middle[k],norm,strict,args.semantic_classes,larger,args.seed)
                # A crash may discard an incomplete predicate. Earlier predicates are atomic.
                tmp=dest.with_suffix(".partial");tmp.write_text(json.dumps(e,allow_nan=False)+'\n');tmp.replace(dest)
            if i%100==0:print(f"{i}/{len(records)} predicates",flush=True)
        record_results(folder,records,digest(bound))


if __name__=="__main__":
    main()
