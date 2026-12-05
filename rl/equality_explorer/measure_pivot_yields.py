"""Measure downstream mutation discoveries of verified rewrites on their own training roots."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
import importlib.util
import json
import multiprocessing
from multiprocessing.util import Finalize
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from . import transfer_check
from .discovery_audit import native_status, validate_accepted
from .exclusion_mutation import SearchPool, mutation_menu
from .exclusion_oracle import ExclusionOracle
from .expand_rewrite_bank import inventories
from .hybrid_mutation import keyed_menu
from .open_novelty import classify
from .qlora_oracle import verify_build
from .rewrite_retrieval import IDENTITY, read_rows, validate_entry, write_rows
from .score_exclusion import checked_native, digest, read, write
from .train import stable_seed
from .verifier import Verifier

BUDGET = 16
STREAM = "training-pivot-yield-v1"
DEPS = ("measure_pivot_yields.py", "expand_rewrite_bank.py", "hybrid_mutation.py", "exclusion_mutation.py",
        "proposals.py", "policy.py", "mutation_membership.py", "train.py", "score_exclusion.py", "exclusion_oracle.py", "rewrite_retrieval.py",
        "rewrite_normalizer.py", "qlora_oracle.py", "open_novelty.py", "discovery_audit.py", "verifier.py",
        "transfer_check.py", "TransferCheck.java", "train_mined.py", "data.py", "vocab.py")


def freeze(args):
    report = read(args.bank_report)
    settings = report["settings"]
    if (not report["complete"] or report["sha256"] != digest(args.bank)
            or settings["data_sha256"] != digest(args.data) or settings["embargo_sha256"] != digest(args.embargo)):
        raise ValueError("Bank or training inventory does not match its growth receipt")
    verify_build(args.classes, args.normalizer, args.release)
    protocol = dict(seed=args.seed, stream=STREAM, budget=BUDGET, examples=report["expanded"],
                    bank_sha256=report["sha256"], bank_report_sha256=digest(args.bank_report),
                    data_sha256=settings["data_sha256"], embargo_sha256=settings["embargo_sha256"],
                    roots="original registered train predicate; held-out groups and permanently embargoed roots excluded",
                    menu="full eligible one-site edits on bank candidate; uniform raw spellings with replacement",
                    exclusion="initial frozen bank at original root; add only verified novel children; separate history per pivot",
                    credit="normalized distinct outside CanDis, nonteacher, noninput, Rewarder 1, SAT4J scopes 3/4/5",
                    normalization_runtime_sha256=digest(args.runtime), normalizer_build_sha256=digest(args.normalizer/"build.json"),
                    strict_classes_sha256={p.name:digest(p) for p in sorted((args.classes/"explorer").glob("*.class"))},
                    semantic_fallback_sha256=digest(args.semantic/"explorer/SemanticVerifier.class"),
                    code_sha256={name:digest(Path(__file__).parent/name) for name in DEPS})
    path = args.output/"pivot-yields.protocol.json"
    if path.exists() and read(path) != protocol:
        raise ValueError("Run protocol changed, refusing to resume")
    write(path, protocol)
    return digest(path), protocol


def load_families(args, protocol):
    train, teachers, excluded, held_groups = inventories(args.data)
    for row in read_rows(args.embargo):
        if set(row["reasons"]) - {"pilot_train"}:
            excluded.add(row["input_key"])
    families = defaultdict(list)
    ids = set()
    for row in read_rows(args.bank):
        validate_entry(row)
        key = row["input_key"]
        if (key in excluded or row["group"] in held_groups or any(train[key][k] != row[k] for k in IDENTITY)
                or row["example_id"] in ids):
            raise ValueError("Duplicate or ineligible bank example")
        ids.add(row["example_id"])
        families[key].append(row)
    if len(ids) != protocol["examples"]:
        raise ValueError("Incomplete frozen bank")
    return [(train[k], sorted(teachers[k]), pivots) for k, pivots in families.items()]


def start_worker(args, binding):
    global env
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=20)
    spec = importlib.util.spec_from_file_location("training_pivot_runtime", args.runtime)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    norm = stack.enter_context(mod.bind()(args.normalizer, args.release))
    strict = stack.enter_context(Verifier(args.classes, args.release, timeout=60))
    tmp = stack.enter_context(TemporaryDirectory())
    larger = transfer_check.Worker(transfer_check.build(tmp,args.release), timeout=60)
    stack.callback(larger.close)
    env = args,binding,norm,strict,larger


def measure_family(family):
    args,binding,norm,strict,larger = env
    root,teachers,pivots = family
    k = root["input_key"]
    src = norm.normalize(root["context"], root["source"])
    teacher_norms = [norm.normalize(root["context"],t) for t in teachers]
    if not teachers or any(n.get("unresolved_obligations") for n in [src,*teacher_norms]):
        raise ValueError("Unresolved training reference")
    ref = dict(source=src["normalized_sha256"], source_ast=src["ast_sha256"],
               teachers=sorted({n["normalized_sha256"] for n in teacher_norms}))
    known = {p["normalized_candidate"] for p in pivots}
    if len(known) != len(pivots):
        raise ValueError("Duplicate bank pair")

    @lru_cache(maxsize=None)
    def score(text):
        return checked_native(strict,root,text,args.semantic)

    @lru_cache(maxsize=None)
    def transfer(text):
        query = dict(root,candidate=text)
        checks = larger.check(query)["checks"]
        if any(c["status"] in {"ERROR","TIMEOUT"} for c in checks):
            checks = larger.check(query)["checks"]
        return checks

    for p in pivots:
        dst = p["normalized_candidate"]
        if p["normalized_source"] != ref["source"] or p["teacher_keys"] != ref["teachers"]:
            raise ValueError("Frozen bank source or teacher key does not match the original train record")
        path = args.output/"pivot-yield-evidence"/(p["example_id"]+".json")
        if path.exists():
            if read(path)["protocol_sha256"] != binding:
                raise ValueError("Evidence bound to another experiment")
            continue
        if norm.normalize(root["context"],p["candidate"])["normalized_sha256"] != dst:
            raise ValueError("Pivot form changed")
        options, keys = keyed_menu(root,p["candidate"],norm,strict)
        seed = stable_seed(args.seed,STREAM,k,dst)
        pool = SearchPool(options,keys,seed,found=known)
        oracle = ExclusionOracle([root],{k:ref},lambda _,s:score(s),norm.normalize,lambda _,s:transfer(s),budget=BUDGET)
        oracle.histories[k].found.update(known)
        attempts = []
        for i in range(1,BUDGET+1):
            if not pool.available:
                break
            text = pool.propose()
            ack = oracle.score(dict(input_key=k,id=root["id"],ordinal=i,seed=seed,candidate=text))
            ack["eligible_before_draw"] = len(pool.available)
            pool.acknowledge(text,ack)
            attempts.append(ack)
        evidence = dict(protocol_sha256=binding,input_key=k,id=root["id"],example_id=p["example_id"],
                        pivot_normalized_key=dst,seed=seed,allocation=BUDGET,initial_exclusions=sorted(known),
                        references=ref,menu=[[t,keys[t]] for t in options],attempts=attempts)
        write(path,evidence)
    return len(pivots)


def replay_evidence(args, binding, family, p):
    root,_,pivots = family
    path = args.output/"pivot-yield-evidence"/(p["example_id"]+".json")
    e = read(path)
    k = root["input_key"]
    dst = p["normalized_candidate"]
    if (e["example_id"] != p["example_id"] or e["protocol_sha256"] != binding or e["input_key"] != k
            or e["id"] != root["id"] or e["pivot_normalized_key"] != dst or e["allocation"] != BUDGET):
        raise ValueError("Pivot evidence mismatch")
    known = {q["normalized_candidate"] for q in pivots}
    expected_seed = stable_seed(args.seed,STREAM,k,dst)
    if expected_seed != e["seed"] or set(e["initial_exclusions"]) != known:
        raise ValueError("Pivot RNG or initial exclusions changed")
    options = mutation_menu(root["context"],p["candidate"])
    if options != [text for text,_ in e["menu"]] or len(set(options)) != len(options):
        raise ValueError("Recomputed menu differs")
    keys = dict(e["menu"])
    rng = random.Random(expected_seed)
    found = set(known)
    children = []
    for ordinal,a in enumerate(e["attempts"],1):
        available = [t for t in options if keys[t] not in found]
        text = available[rng.randrange(len(available))]
        if (a["candidate"] != text or a["ordinal"] != ordinal or a["normalized_candidate"] != keys[text]
                or a["eligible_before_draw"] != len(available) or a["id"] != root["id"] or a["input_key"] != k):
            raise ValueError("Independent seeded draw replay differs")
        if a["discovery"]:
            v = a["verification"]
            validate_accepted(v)
            if (not classify(v,0.)["novelty_eligible"] or not native_status(a["scopes4_5"]) or a.get("unresolved_normalization")
                    or keys[text] in {p["normalized_source"],*p["teacher_keys"]} or keys[text] in found or keys[text] is None
                    or v["source_ast_sha256"] != p["source_norm"]["ast_sha256"]):
                raise ValueError("Invalid or duplicate verified child")
            found.add(keys[text])
            children.append(keys[text])
    draws = len(e["attempts"])
    if draws > BUDGET or (draws < BUDGET and any(keys[t] not in found for t in options)):
        raise ValueError("Unjustified budget mismatch")
    return dict(example_id=p["example_id"], input_key=k,pivot_normalized_key=dst,distinct_verified=len(children),
                allocation=BUDGET,draws=draws,verified_children=children,evidence_sha256=digest(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank","bank-report","data","embargo","classes","runtime","normalizer","semantic","release","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--seed",type=int,default=410377)
    args=parser.parse_args()
    (args.output/"pivot-yield-evidence").mkdir(parents=True,exist_ok=True)
    binding,protocol = freeze(args)
    families = load_families(args,protocol)
    print(f"Frozen {protocol['examples']} bank examples in {len(families)} train predicates; protocol {binding}",flush=True)
    done=0
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork"),
                             initializer=start_worker,initargs=(args,binding)) as pool:
        for n in pool.map(measure_family,families):
            done += n
            if done//50 != (done-n)//50:
                print(f"Measured {done}/{protocol['examples']} pivots",flush=True)
    scores = [replay_evidence(args,binding,f,p) for f in families for p in f[2]]
    out = args.output/"pivot-yields.jsonl"
    write_rows(out,scores,sort_keys=True)
    report = dict(complete=True,bank_sha256=protocol["bank_sha256"],protocol_sha256=binding,
                  sha256=digest(out),examples=len(scores),roots=len(families),allocation_per_pivot=BUDGET,
                  allocated=BUDGET*len(scores),draws=sum(r["draws"] for r in scores),
                  pivot_child_credits=sum(r["distinct_verified"] for r in scores),
                  distinct_root_children=len({(r["input_key"],c) for r in scores for c in r["verified_children"]}),
                  histogram=dict(sorted(Counter(r["distinct_verified"] for r in scores).items())),
                  samples_replayed=len(scores),evidence_directory="pivot-yield-evidence")
    write(args.output/"pivot-yields.report.json",report)
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
