"""Select train inputs with a verified, normalized nonteacher rewrite found by uniform search."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import random
import sys
import tempfile
import threading
import time


def digest(path):
    with path.open("rb") as stream:
        hasher = sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(data)
        return hasher.hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def run(args):
    base = args.previous.resolve()
    output = args.run.resolve()
    source = base / "source"
    protocol = read(base / "protocol.json")
    strict = Path(protocol["parent_run"])
    training_report = read(base / "control/model/report.json")
    config = training_report["configuration"]
    release = Path(config["source_root"])
    classes = Path(config["classes"])
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(base / "audit"))
    from rl.equality_explorer.data import alpha_key
    from rl.equality_explorer.open_novelty import INFRA, classify, verify_runtime
    from rl.equality_explorer.policy import Prompt, menu_options
    from rl.equality_explorer.proposals import proposal_candidates
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    from rl.equality_explorer.train import stable_seed
    from rl.equality_explorer.verifier import Verifier
    from recipe import transfer_check

    started = time.monotonic()
    data = strict / "data/examples.jsonl"
    teacher_path = base / "normalizer/train.jsonl"
    teacher_report = read(base / "normalizer/train-report.json")
    normalizer_sha = digest(base / "normalizer/build.json")
    if (not teacher_report["complete"] or not training_report["complete"] or teacher_report["split"]!="train"
        or teacher_report["normalizer_build_sha256"] != normalizer_sha
        or training_report["normalizer_build_sha256"] != normalizer_sha
        or digest(teacher_path) != teacher_report["catalog_sha256"]
        or digest(data) != protocol["dataset_sha256"] or teacher_report["data_sha256"]!=protocol["dataset_sha256"]):
        raise ValueError("Input receipts disagree")
    verify_runtime(SimpleNamespace(data=data, verifier_receipt=strict/"verifier-build-receipt.json",
                                   classes=classes, source_root=release))
    inputs = {}
    row_inputs = {}
    for d in lines(data):
        if d["split"] != "train":
            continue
        key = sha256(alpha_key(d["context"]+" "+d["source"]).encode()).hexdigest()
        if d["id"] in row_inputs: raise ValueError("Duplicate training row")
        row_inputs[d["id"]] = key
        record = {k:d[k] for k in ("id","context","source","origin","group")}
        representative = inputs.setdefault(key, record)
        if (record["context"], record["source"]) != (representative["context"], representative["source"]):
            raise ValueError("Training input namespace requires transported teacher keys")
    source_keys = {}
    teachers = defaultdict(set)
    teacher_ids = set()
    for t in lines(teacher_path):
        k = t["input_key"]
        if t["split"]!="train" or row_inputs[t["id"]]!=k or t["id"] in teacher_ids:
            raise ValueError("Teacher catalog mismatch")
        teacher_ids.add(t["id"])
        key = (t["source_ast_sha256"],t["normalized_source_sha256"])
        if source_keys.setdefault(k,key)!=key: raise ValueError("Source identity mismatch")
        teachers[k].add(t["normalized_candidate_sha256"])
    if len(inputs)!=3568 or len(row_inputs)!=3708 or teacher_ids!=row_inputs.keys():
        raise ValueError("Training corpus incomplete")
    model = SimpleNamespace(config=SimpleNamespace(positions=512))
    ledger_dir = output/"mining"
    ledger_dir.mkdir(exist_ok=True)
    selection_dir = output/"selection"
    selection_dir.mkdir(exist_ok=True)
    if (selection_dir/"report.json").exists():
        raise FileExistsError("Completed training selection already exists")
    local = threading.local()
    workers = []
    native_timeout = 40
    raw_timeout = config["timeout"]
    build_files = ("data.py","open_novelty.py","policy.py","train.py","proposals.py","verifier.py",
                   "vocab.py","rewrite_normalizer.py")
    code = {name:digest(source/"rl/equality_explorer"/name) for name in build_files}
    for name in set(code) & set(training_report["code_sha256"]):
        if code[name] != training_report["code_sha256"][name]: raise ValueError("Frozen code drift: "+name)

    def process(item):
        input_key,row = item
        if not hasattr(local,"verifier"):
            local.verifier = Verifier(classes,release,raw_timeout)
            local.normalizer = RewriteNormalizer(base/"normalizer",release)
            local.transfer = transfer_check.Worker(stock_command,native_timeout)
            workers.append((local.verifier,local.normalizer,local.transfer))
        context, source_text = row["context"],row["source"]
        prompt = Prompt.read(context,source_text)
        options, ed = menu_options(model,prompt,proposal_candidates(source_text))
        candidates = [j for j,e in enumerate(ed) if len(e.replacement)-1<=32]
        seed = stable_seed(7493,"train-mining",row["id"],"uniform_menu")
        slots = random.Random(seed).choices(candidates,k=8) if candidates else [None]*8
        scored = {}
        draws = []
        witnesses = []
        for ordinal, j in enumerate(slots,1):
            candidate = options[j] if j is not None else source_text
            cache_hit = candidate in scored
            if not cache_hit:
                verdict = local.verifier.score(context,source_text,candidate)
                retries = []
                if verdict["status"] in INFRA:
                    retries.append(verdict)
                    local.verifier.close()
                    verdict = local.verifier.score(context,source_text,candidate)
                    if verdict["status"] in INFRA:
                        raise RuntimeError(f"Unresolved verifier failure at {input_key}: {verdict}")
                qualified = classify(verdict,0.)["novelty_eligible"]
                decision = "outside_check_failed"
                normalization = None
                wider = []
                if qualified:
                    if source_keys[input_key][0] != verdict["source_ast_sha256"]:
                        raise ValueError("Scope-3 source AST differs from teacher inventory")
                    normalization = local.normalizer.normalize(context,candidate)
                    if normalization["ast_sha256"] != verdict["candidate_ast_sha256"]:
                        raise ValueError("Scope-3 and normalizer candidate AST differ")
                    normalized = normalization["normalized_sha256"]
                    if normalized==source_keys[input_key][1]:
                        decision="normalized_input"
                    elif normalized in teachers[input_key]:
                        decision="normalized_teacher"
                    else:
                        query = dict(id=ordinal,context=context,source=source_text,candidate=candidate)
                        wider=local.transfer.check(query)["checks"]
                        if any(c["status"] in ("ERROR","TIMEOUT") for c in wider):
                            retries.append(dict(wider=wider))
                            local.transfer.close()
                            wider=local.transfer.check(query)["checks"]
                        if any(c["status"] in ("TIMEOUT","ERROR") for c in wider):
                            raise RuntimeError(f"Unresolved wider-scope failure at {input_key}: {wider}")
                        ok=all(c["status"]=="BOUNDED_EQUIVALENT" and c["counterexample"] is False and
                               c["positive_sat"] is True and c["negative_sat"] is True and c["scope"]==n and
                               c["bitwidth"]==4 and c["maxseq"]==n for c,n in zip(wider,(4,5),strict=True))
                        decision="verified_nonteacher" if ok else "failed_larger_scope"
                        if ok:
                            witnesses.append(dict(input_key=input_key,id=row["id"],context=context,source=source_text,
                                    candidate=candidate,first_draw=ordinal,origin=row["origin"],group=row["group"],
                                    verdict=verdict,normalization=normalization,scopes4_5=wider))
                scored[candidate]=dict(verification=verdict,decision=decision,normalization=normalization,
                                       scopes4_5=wider,retries=retries)
            draws.append(dict(draw=ordinal,menu_index=j,candidate=candidate,
                              replacement_tokens=0 if j is None else len(ed[j].replacement)-1,
                              cache_hit=cache_hit,**scored[candidate]))
        return dict(**row,input_key=input_key,split="train",seed=seed,menu_options=len(options),
                    length_eligible=len(candidates),draws=draws), witnesses

    decisions, statuses = Counter(),Counter()
    selected_origins, selected_groups = Counter(), Counter()
    nslots = unique_queries = nraw = nnormalized = ninputs = no_menu = retries = 0
    total_options=eligible_options=0
    selected = []
    with tempfile.TemporaryDirectory(prefix="acgn-mining-stock-") as temp:
        stock_command=transfer_check.build(temp,release)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, (ledger_dir/"draws.jsonl").open("x") as ledger, (ledger_dir/"witnesses.jsonl").open("x") as evidence:
                for record, positives in pool.map(process,inputs.items()):
                    print(json.dumps(record,sort_keys=True,allow_nan=False),file=ledger)
                    for pos in positives: print(json.dumps(pos,sort_keys=True,allow_nan=False),file=evidence)
                    ninputs+=1
                    total_options+=record["menu_options"]
                    eligible_options+=record["length_eligible"]
                    no_menu+=int(record["length_eligible"]==0)
                    nraw+=len(positives)
                    nnormalized+=len({w["normalization"]["normalized_sha256"] for w in positives})
                    for d in record["draws"]:
                        nslots+=1
                        statuses[d["verification"]["status"]]+=1
                        decisions[d["decision"]]+=1
                        unique_queries+=int(not d["cache_hit"])
                        retries+=len(d["retries"])*int(not d["cache_hit"])
                    if positives:
                        selected.append(dict(id=record["id"],input_key=record["input_key"]))
                        selected_origins[record["origin"]]+=1
                        selected_groups[record["group"]]+=1
                    if ninputs%250==0:
                        ledger.flush()
                        evidence.flush()
                        print(f"Uniform training mining {ninputs}/{len(inputs)} inputs; {nslots} charged, {len(selected)} selected",flush=True)
        finally:
            for bundle in workers:
                for worker in bundle: worker.close()
    if nslots != len(inputs)*8 or ninputs!=len(inputs) or not selected:
        raise ValueError("Incomplete mining budget or no surviving witnesses")
    sp=ledger_dir/"qualified-inputs.jsonl"
    with sp.open("x") as stream:
        for d in selected: print(json.dumps(d,sort_keys=True),file=stream)
    share = dict(complete=True, selected_sha256=digest(sp),selected_inputs=len(selected),train_input_count=ninputs,
                 proposal_slots=nslots,dataset_sha256=protocol["dataset_sha256"],normalizer_sha256=normalizer_sha,
                 split="train",seed=7493,draws_per_input=8,max_replacement_tokens=32)
    private = dict(**share,elapsed_seconds=time.monotonic()-started,workers=args.workers,
                   exact_scope3_calls=unique_queries,raw_witnesses=nraw,distinct_normalized_pairs=nnormalized,
                   uniform_menu_options=total_options,length_eligible_options=eligible_options,empty_inputs=no_menu,
                   selected_by_origin=selected_origins,selected_by_group=selected_groups,statuses=statuses,decisions=decisions,
                   infrastructure_retries=retries, input_teacher_rows=len(row_inputs),
                   selector_source_sha256=digest(Path(__file__)), references_code_sha256=code,
                   stock_code_sha256={n:digest(base/"audit/recipe"/n) for n in ("transfer_check.py","TransferCheck.java")},
                   normalized_train_catalog_sha256=digest(teacher_path),
                   verifier_receipt_sha256=digest(strict/"verifier-build-receipt.json"),
                   draw_ledger_sha256=digest(ledger_dir/"draws.jsonl"), witness_ledger_sha256=digest(ledger_dir/"witnesses.jsonl"))
    write_json(ledger_dir/"raw-report.json",private)
    print(json.dumps(share),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--previous",type=Path,required=True)
    cli.add_argument("--workers",type=int,default=5)
    run(cli.parse_args())
