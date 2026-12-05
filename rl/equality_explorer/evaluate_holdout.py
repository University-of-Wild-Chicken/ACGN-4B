"""Replay the trained policy and uniform baseline on every eligible held-out input.

Usage: python evaluate_holdout.py --run /path/to/completed-run
All model, sampling, vocabulary and verifier imports come from the run snapshot.
"""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import random
import sys
import threading
import time


MODES = ("open", "menu", "uniform_menu")
RESULT_FIELDS = ("accepted", "status", "syntax_reward", "correctness_reward", "reward",
                 "canonical_equal", "rewarder_score")


def json_rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def dump(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def old_samples(path, selected):
    archive = defaultdict(list)
    for row in json_rows(path):
        phase = row["phase"]
        if phase in ("before_rl", "after_rl") and row["id"] in selected:
            key = (phase, row["id"], row["mode"])
            archive[key].append((row["candidate"], row["verification"]))
    return archive


def same_result(a, b):
    return all(a.get(k) == b.get(k) for k in RESULT_FIELDS)


def valid_result(result):
    s, c = result["syntax_reward"], result["correctness_reward"]
    return (0 <= s <= 1 and 0 <= c <= 1 and math.isclose(result["reward"], s + c)
            and (c > 0) == bool(result["accepted"]))


def run_holdout(args):
    root = args.run.resolve()
    frozen = root / "source"
    training = json.loads((root / "model/report.json").read_text())
    if training.get("complete") is not True:
        raise ValueError("Training report has not reached complete=true")
    sys.path.insert(0, str(frozen))
    import torch
    from rl.equality_explorer import train
    from rl.equality_explorer.policy import draw, menu_options, sample_menu
    from rl.equality_explorer.proposals import proposal_candidates
    from rl.equality_explorer.verifier import Verifier

    base = frozen / "rl/equality_explorer"
    if Path(train.__file__).resolve() != (base / "train.py").resolve():
        raise ValueError("Did not import trainer from frozen snapshot")
    for name, expected in training["code_sha256"].items():
        if train.file_hash(base / name) != expected:
            raise ValueError(f"Training code hash mismatch: {name}")
    receipt = json.loads((root / "verifier-build-receipt.json").read_text())
    for name, expected in receipt["sha256"].items():
        p = Path(name)
        if not p.is_absolute():
            p = frozen / p
        if train.file_hash(p) != expected:
            raise ValueError(f"Verifier receipt hash mismatch: {name}")

    conf = training["configuration"]
    final = args.stage == "rl"
    checkpoint_hash = training["checkpoint_sha256" if final else "warmstart_sha256"]
    if final:
        checkpoint = root / "model/policy.pt"
    else:
        warm = training.get("warmstart",{}).get("loaded_checkpoint") or conf.get("warmstart_checkpoint")
        checkpoint = (root / warm).resolve() if warm else root / "model/warmstart.pt"
    data = root / "data/examples.jsonl"
    if train.file_hash(data) != training["dataset_sha256"] or train.file_hash(checkpoint) != checkpoint_hash:
        raise ValueError("Recorded dataset/checkpoint hash disagrees")
    if conf["samples"] != 4:
        raise ValueError("The training report used a different sampling budget")
    _, records, census = train.load_records(data, conf["positions"])
    if (census != training["dataset"] or
            len(records) != training["dataset"]["test/distinct_eligible_inputs"]):
        raise ValueError("Held-out record selection differs from training report")
    records = train.balanced_order(records, random.Random(train.stable_seed(conf["seed"], "heldout")))
    selected_ids = training["evaluation_ids"]
    if [r.row["id"] for r in records[:len(selected_ids)]] != selected_ids:
        raise ValueError("Original subset is not the prefix of the expanded cohort")
    selected = set(selected_ids)
    old = old_samples(root / "model/rollouts.jsonl", selected)

    out = root / ("holdout" if final else "holdout-warmstart")
    out.mkdir(exist_ok=False)
    # Keep evaluator code with the evidence; training's frozen directory is read-only.
    (out / "evaluate_holdout.py").write_bytes(Path(__file__).read_bytes())
    start = time.monotonic()
    torch.set_num_threads(min(torch.get_num_threads(),4))
    provenance = dict(stage=args.stage, dataset_sha256=training["dataset_sha256"], seed=conf["seed"])
    if final:
        provenance["warmstart_sha256"] = training["warmstart_sha256"]
    model = train.load_policy(checkpoint, conf["device"], expected_provenance=provenance)
    if str(torch.__version__) != training["torch"] or torch.cuda.get_device_name() != training["device"]:
        raise ValueError("Runtime differs from trained CUDA setup")

    verifier_count = args.workers
    local = threading.local()
    workers = []
    # Concurrent requests always go to worker-local JVMs. Only the main thread
    # reads/writes the futures cache. Keys retain the exact three raw strings.
    cache = {}
    hits = Counter()
    unique_statuses = Counter()
    metrics = {m: train.Metrics() for m in MODES}
    complete_groups = Counter()
    comparisons = Counter()
    old_transition = {m:Counter() for m in ("open","menu")}
    discrepancies = []
    source_pass = {}

    def verify(context, source, candidate):
        if not hasattr(local, "verifier"):
            local.verifier = Verifier(conf["classes"], conf["source_root"], conf["timeout"])
            workers.append(local.verifier)
        return local.verifier.score(context, source, candidate)

    def proposals(record, mode):
        row = record.row
        seed = train.stable_seed(conf["seed"], "evaluation", row["id"], mode)
        torch.manual_seed(seed)
        if mode == "open":
            edits = draw(model, record.prompt, conf["samples"], conf["max_new_tokens"], conf["temperature"])
            return [e.render(record.prompt.source) for e in edits]
        menu = proposal_candidates(row["source"])
        if mode == "uniform_menu":
            options, _ = menu_options(model, record.prompt, menu)
            return random.Random(seed).choices(options, k=conf["samples"]) if options else []
        return sample_menu(model,row["context"],row["source"],menu,conf["samples"],conf["menu_temperature"])

    def consume(record, groups, stream, per_source):
        row = record.row
        passed = {}
        for mode, draws in groups.items():
            results = []
            for sample,(candidate, job, cached) in enumerate(draws,1):
                result = job.result()
                if not valid_result(result):
                    raise ValueError(f"Inconsistent verifier result for {row['id']}: {result}")
                results.append(result)
                (hits if cached else unique_statuses)[result["status"]] += 1
                stream.write(json.dumps(dict(id=row["id"],input_key=record.input_key,group=row["group"],
                    origin=row["origin"],mode=mode,sample=sample,candidate=candidate,
                    cache_hit=cached,verification=result),allow_nan=False)+"\n")
            metrics[mode].add(record,results)
            complete_groups[(mode,len(draws))] += 1
            passed[mode] = any(v["accepted"] for v in results)
            if row["id"] in selected:
                # Training sampled uniform only pre-RL. Its sampling is weight-independent.
                phase = "after_rl" if final and mode!="uniform_menu" else "before_rl"
                archived = old[(phase,row["id"],mode)]
                match = (len(archived)==len(draws) and
                         all(old_text==draw[0] and same_result(old_v,new_v)
                             for (old_text,old_v),draw,new_v in zip(archived,draws,results)))
                comparisons["groups"]+=1
                comparisons["matching_groups"]+=int(match)
                comparisons["matching_draws"]+=sum(
                    old_text==draw[0] and same_result(old_v,new_v)
                    for (old_text,old_v),draw,new_v in zip(archived,draws,results))
                comparisons["compared_draws"]+=max(len(archived),len(draws))
                if not match:
                    discrepancies.append(dict(id=row["id"],mode=mode,archive_phase=phase,
                        archived=archived,observed=[(d[0],v) for d,v in zip(draws,results)]))
                if mode != "uniform_menu":
                    before = any(v["accepted"] for _,v in old[("before_rl",row["id"],mode)])
                    old_transition[mode][f"{int(before)}_to_{int(passed[mode])}"] += 1
        source_pass[row["id"]] = passed
        per_source.write(json.dumps(dict(id=row["id"],input_key=record.input_key,origin=row["origin"],
             group=row["group"],pass_at_4=passed,sample_counts={m:len(d) for m,d in groups.items()}))+"\n")
        stream.flush()
        per_source.flush()

    backlog = deque()
    try:
        with ExitStack() as stack:
            stream = stack.enter_context((out / "rollouts.jsonl").open("x"))
            per_source = stack.enter_context((out / "per-input.jsonl").open("x"))
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=verifier_count))
            stack.enter_context(torch.no_grad())
            for i,record in enumerate(records,1):
                groups = {}
                for mode in MODES:
                    draws = []
                    for candidate in proposals(record,mode):
                        key=(record.row["context"],record.row["source"],candidate)
                        hit = key in cache
                        if not hit:
                            cache[key] = executor.submit(verify,*key)
                        draws.append((candidate,cache[key],hit))
                    groups[mode] = draws
                backlog.append((record,groups))
                if len(backlog) >= verifier_count * 4:
                    consume(*backlog.popleft(),stream,per_source)
                if i==1 or i%50==0:
                    print(f"Sampled {i}/{len(records)} held-out prompts",flush=True)
            while backlog:
                consume(*backlog.popleft(),stream,per_source)
    finally:
        for w in workers: w.close()

    reports = {mode:result.report() for mode,result in metrics.items()}
    count = Counter((r.row["origin"], *[source_pass[r.row["id"]][m] for m in MODES]) for r in records)
    paired = [{"origin":k[0],**dict(zip(MODES,k[1:])), "prompts":v} for k,v in sorted(count.items())]
    dump(out/"discrepancies.json",discrepancies)
    summary = dict(complete=True,stage=args.stage,checkpoint_sha256=checkpoint_hash,
        data_sha256=training["dataset_sha256"],training_report_sha256=train.file_hash(root/"model/report.json"),
        verifier_receipt_sha256=train.file_hash(root/"verifier-build-receipt.json"),
        evaluator_sha256=train.file_hash(out/"evaluate_holdout.py"),elapsed_seconds=time.monotonic()-start,
        heldout=len(records),deduplication=census,seed=conf["seed"],samples=conf["samples"],
        max_new_tokens=conf["max_new_tokens"],temperature=conf["temperature"],
        menu_temperature=conf["menu_temperature"],workers=verifier_count,metrics=reports,
        sampling="with replacement; duplicates preserved",cache_key="exact context, source and candidate strings",
        unique_verifications=len(cache),cache_hits=sum(hits.values()),cache_hit_statuses=dict(hits),
        fresh_verification_statuses=dict(unique_statuses),count_of_prompts_by_draw_count={
            mode: {str(n):v for (m,n),v in complete_groups.items() if m==mode} for mode in MODES},
        subset_replay=dict(original_prompts=len(selected_ids),**comparisons),
        before_to_evaluated_pass_at_4={m:dict(c) for m,c in old_transition.items()},paired_pass=paired,
        artifacts={f:train.file_hash(out/f) for f in ("rollouts.jsonl","per-input.jsonl","discrepancies.json")})
    dump(out/"report.json",summary)
    print(f"Completed {len(records)} prompts, {len(cache)} verifier calls, {sum(hits.values())} reused draws, "
          f"{len(discrepancies)} subset discrepancies",flush=True)


def compare_stages(root):
    """Pair final and warm policies by held-out input and preserved sample ordinal."""
    paths = [root/"holdout-warmstart", root/"holdout"]
    pre, post = [json.loads((d/"report.json").read_text()) for d in paths]
    for key in ("heldout","data_sha256","training_report_sha256","seed","samples","max_new_tokens",
                "temperature","menu_temperature"):
        if pre[key] != post[key]:
            raise ValueError(f"Stage evidence differs at {key}")
    by_stage = [{r["id"]:r for r in json_rows(d/"per-input.jsonl")} for d in paths]
    by_origin = defaultdict(lambda: {m:Counter() for m in MODES})
    overall = {m:Counter() for m in MODES}
    if by_stage[0].keys()!=by_stage[1].keys() or len(by_stage[0])!=pre["heldout"]:
        raise ValueError("Warm and post-RL cohorts differ")
    for rid,a in by_stage[0].items():
        b=by_stage[1][rid]
        if any(a[k]!=b[k] for k in ("origin","input_key","group","sample_counts")):
            raise ValueError(f"Input identity or budget changed for {rid}")
        for m in MODES:
            old,new = a["pass_at_4"][m], b["pass_at_4"][m]
            transition = f"{int(old)}_to_{int(new)}"
            by_origin[a["origin"]][m][transition] += 1
            overall[m][transition] += 1
    uniform = [{(r["id"],r["sample"]):r for r in json_rows(d/"rollouts.jsonl")
                if r["mode"]=="uniform_menu"} for d in paths]
    if uniform[0].keys()!=uniform[1].keys():
        raise ValueError("Uniform policy draw keys differ")
    matches=sum(a["candidate"]==uniform[1][k]["candidate"] and
                same_result(a["verification"],uniform[1][k]["verification"])
                for k,a in uniform[0].items())
    dump(root/"holdout-comparison.json",
         dict(complete=True, cohort=pre["heldout"], samples=pre["samples"],
              data_sha256=pre["data_sha256"],warm_checkpoint_sha256=pre["checkpoint_sha256"],
              final_checkpoint_sha256=post["checkpoint_sha256"],uniform_draws=len(uniform[0]),
              uniform_matching_draws=matches,warm_to_final_pass_at_4=overall,by_origin=by_origin))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--workers",choices=(1,2,3),type=int,default=3)
    parser.add_argument("--stage",choices=("rl","warmstart"),default="rl")
    args=parser.parse_args()
    run_holdout(args)
    if args.stage=="warmstart" and (args.run/"holdout/report.json").is_file():
        compare_stages(args.run)
