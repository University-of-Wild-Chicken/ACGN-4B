"""Stream and resume per-predicate exclusion scoring from JSONL generation ledgers."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

from . import transfer_check
from .exclusion_oracle import ExclusionOracle, summarize
from .qlora_oracle import heldout_records, input_key, verify_build
from .rewrite_normalizer import RewriteNormalizer
from .train_mined import rows
from .verifier import Verifier


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def repair_tail(path):
    """Discard an interrupted final append, leaving every committed full row intact."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as f:
        pos = f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        while pos:
            start = max(0, pos - 65536)
            f.seek(start)
            at = f.read(pos-start).rfind(b"\n")
            if at >= 0:
                f.truncate(start+at+1)
                return
            pos = start
        f.truncate(0)


def stream_groups(path, report, wait):
    while not path.is_file():
        if not wait:
            raise FileNotFoundError(path)
        time.sleep(0.05)
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if line.endswith(b"\n"):
                yield json.loads(line)
                continue
            f.seek(pos)
            if report.exists() and read(report).get("complete"):
                if f.tell() == path.stat().st_size:
                    break
                if line and not line.endswith(b"\n") and pos+len(line)==path.stat().st_size:
                    raise ValueError("Completed generation ledger ends with a partial record")
                continue
            if not wait:
                raise ValueError("Generation report is incomplete; --follow waits for its worker")
            time.sleep(0.05)


def checked_native(verifier, row, text, semantic):
    v = verifier.score(row["context"], row["source"], text)
    if v["status"] in ("WORKER_ERROR", "TIMEOUT"):
        v = verifier.score(row["context"], row["source"], text)
    if v["status"] != "CANONICAL_ERROR" or semantic is None:
        return v
    from .verifier_build import class_tree
    semantic = Path(semantic).resolve()
    build = json.loads((Path(verifier.classes).parent / "build.json").read_text())["build"]
    if class_tree(semantic) != build["semantic_classes"]:
        raise ValueError("Semantic probe differs from the frozen build")
    cp = os.pathsep.join([str(semantic), str(verifier.classes), str(verifier.source_root/"lib"/"*")])
    cmd = ["java","-Xmx768m","-XX:ActiveProcessorCount=2","-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
           "-cp", cp, "explorer.SemanticVerifier"]
    req = {"id":v["id"], "context":row["context"], "source":row["source"], "candidate":text}
    proc = subprocess.run(cmd, input=json.dumps(req)+"\n", text=True, capture_output=True,
                          cwd=verifier.source_root, check=True, timeout=90)
    typed, sem = map(json.loads, proc.stdout.splitlines())
    if typed != {"event":"typed","id":v["id"]} or not v["typed"]:
        raise ValueError("Independent semantic probe disagrees with the failing verifier on typing")
    for k in ("id","scope","bitwidth","maxseq","typed","candidate_ast_sha256","source_ast_sha256","syntax_reward"):
        if sem[k] != v[k]:
            raise ValueError(f"Independent semantic probe has a different {k}")
    if sem.get("canonical_equal") is not None or "command_rules" in sem:
        raise ValueError("Semantic probe supplied a spurious CanDis verdict")
    sem.update(canonical_status="CANONICAL_ERROR", pinned_candis_error=v)
    return sem


def build_references(records, data, normalizer):
    teachers = defaultdict(set)
    for row in rows(data):
        if row["split"] == "test":
            teachers[input_key(row)].add(row["target"])
    refs = {}
    for row in records:
        key = row["input_key"]
        norm = normalizer.normalize
        src = norm(row["context"],row["source"])
        known = [norm(row["context"],t) for t in sorted(teachers[key])]
        if not known or src.get("unresolved_obligations") or any(t.get("unresolved_obligations") for t in known):
            raise ValueError(f"Unresolved input or teacher for {key}")
        refs[key] = {"source":src["normalized_sha256"],"source_ast":src["ast_sha256"],
                     "teachers":sorted({t["normalized_sha256"] for t in known})}
    return refs


def run(args):
    folder = args.run/"scored"/args.arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"scorer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(args, folder)


def run_locked(args, folder):
    gen = args.run/"generated"/args.arm
    verify_build(args.classes, args.normalizer, args.release)
    records = heldout_records(args.data, args.inputs, args.seed)
    if args.schedule:
        schedule = list(rows(args.schedule))
        if len(records)!=len(schedule) or any(any(a[k]!=b[k] for k in a) for a,b in zip(records,schedule)):
            raise ValueError("Held-out schedule differs from the registered frozen records")
    normalizer = RewriteNormalizer
    if args.normalizer_runtime:
        path=args.normalizer_runtime.resolve()
        spec=importlib.util.spec_from_file_location("pinned_exclusion_runtime",path)
        runtime=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runtime)
        normalizer=runtime.bind()
    history=list(rows(args.history)) if args.history else []
    parameters = {"arm":args.arm,"budget":args.budget,"inputs":args.inputs,"seed":args.seed,
                  "history_sha256":digest(args.history) if args.history else None,"data_sha256":digest(args.data),
                  "worker_sha256":digest(args.classes/"explorer/EqualityVerifier.class"),
                  "exclusion":"confirmed_finds_only",
                  "schedule_sha256":digest(args.schedule) if args.schedule else None,
                  "release_jars":{p.name:digest(p) for p in sorted((args.release/"lib").glob("*.jar"))},
                  "transfer_source_sha256":digest(Path(transfer_check.__file__).with_name("TransferCheck.java")),
                  "normalizer_sha256":digest(args.normalizer/"build.json"),
                  "normalizer_runtime_sha256":digest(args.normalizer_runtime) if args.normalizer_runtime else None,
                  "semantic_worker_sha256":digest(args.semantic_classes/"explorer/SemanticVerifier.class") if args.semantic_classes else None,
                  "oracle_sha256":digest(Path(__file__).with_name("exclusion_oracle.py")),
                  "scorer_sha256":digest(Path(__file__))}
    binding=folder/"protocol.json"
    if binding.exists() and read(binding)!=parameters:
        raise ValueError("Scorer configuration changed during a run")
    if not binding.exists() and (folder/"draws.jsonl").exists():
        raise ValueError("Scored ledger lacks its protocol")
    write(binding,parameters)
    scored=folder/"draws.jsonl"
    repair_tail(scored)
    with ExitStack() as stack:
        norm=stack.enter_context(normalizer(args.normalizer,args.release))
        verifier=stack.enter_context(Verifier(args.classes,args.release,timeout=60))
        build=folder/"transfer-classes"
        build.mkdir(exist_ok=True)
        larger=transfer_check.Worker(transfer_check.build(build,args.release),timeout=60)
        stack.callback(larger.close)
        def transfer(row,text):
            pair={**row,"candidate":text}
            result=larger.check(pair)["checks"]
            if any(s["status"] in ("TIMEOUT","ERROR") for s in result):
                result=larger.check(pair)["checks"]
            return result
        refs=build_references(records,args.data,norm)
        write(folder/"references.json",refs)
        oracle=ExclusionOracle(records,refs,lambda r,c:checked_native(verifier,r,c,args.semantic_classes),
                               norm.normalize,transfer,history,budget=args.budget)
        original=iter(rows(scored)) if scored.exists() else iter(())
        # Limit the prefix iterator: the same file is subsequently extended.
        prefix_count=sum(1 for _ in rows(scored)) if scored.exists() else 0
        total=0
        with scored.open("a") as ledger:
            for generated in stream_groups(gen/"draws.jsonl",gen/"report.json",args.follow):
                try:
                    if total<prefix_count:
                        old=next(original)
                        if any(old[k]!=generated[k] for k in ("id","input_key","ordinal","candidate","seed")):
                            raise ValueError("Generated ledger changed within completed prefix")
                        oracle.histories[old["input_key"]].observe(old)
                    else:
                        outcome=oracle.score(generated)
                        ledger.write(json.dumps(outcome,ensure_ascii=True,allow_nan=False)+"\n")
                        ledger.flush()
                except Exception:
                    write(folder/"failed-draw.json",generated)
                    raise
                total+=1
        if total<prefix_count:
            raise ValueError("Generator lost a previously scored row")
    result=summarize(records,rows(scored),args.budget)
    gen_report=read(gen/"report.json")
    generated_hash=digest(gen/"draws.jsonl")
    validate_generation(gen_report,parameters,total,generated_hash)
    if total != result["counts"].get("draws", 0):
        raise ValueError("Scored ledger count does not match its raw ledger")
    output=folder/"discoveries.jsonl"
    with output.with_suffix(".tmp").open("w") as f:
        for row in rows(scored):
            if row["discovery"] or row["possible_discovery"]:
                f.write(json.dumps(row,allow_nan=False)+"\n")
    output.with_suffix(".tmp").replace(output)
    result.update(arm=args.arm,seed=args.seed,generated_sha256=generated_hash, generator_report_sha256=digest(gen/"report.json"),
                  draws_sha256=digest(scored),discoveries_sha256=digest(output),references_sha256=digest(folder/"references.json"),
                  protocol_sha256=digest(binding))
    write(folder/"summary.json",result)
    print(json.dumps({"arm":args.arm, "counts":result["counts"], "hit_at":result["hit_at"]}),flush=True)


def validate_generation(report, parameters, total, generated_hash):
    settings = report.get("settings", report)
    if (report["complete"] is not True or report["draws"] != total
            or report["inputs"] != parameters["inputs"]
            or report.get("arm", parameters["arm"]) != parameters["arm"]):
        raise ValueError("Generator arm, input or draw count differs from the scorer")
    for name in ("schedule_sha256", "history_sha256", "seed"):
        if settings.get(name) != parameters[name]:
            raise ValueError(f"Generator and scorer disagree on {name}")
    if settings.get("budget", settings.get("raw_budget")) != parameters["budget"]:
        raise ValueError("Generator and scorer draw budgets differ")
    if report.get("draws_sha256", report.get("ledger_sha256")) != generated_hash:
        raise ValueError("Generator ledger differs from its reported digest")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","data","classes","normalizer","release"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--history",type=Path)
    p.add_argument("--schedule",type=Path)
    p.add_argument("--semantic-classes",type=Path,help="Strict worker variant with only the CanDis stage removed")
    p.add_argument("--normalizer-runtime",type=Path,help="Pinned normalizer provider exporting bind()")
    p.add_argument("--arm",required=True)
    p.add_argument("--inputs",default=649,type=int)
    p.add_argument("--seed",default=7493,type=int)
    p.add_argument("--budget",default=32,type=int)
    p.add_argument("--follow",action="store_true")
    run(p.parse_args())

if __name__=="__main__":
    main()
