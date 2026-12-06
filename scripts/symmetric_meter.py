"""Per-batch CUDA timing and per-draw SAT counters for the unchanged eight-way decoder."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rl.equality_explorer import qlora_oracle as oracle
from rl.equality_explorer import qlora_train as qwen
from scripts import frontier_meter, replicate


def generate(work, base):
    dest = work/"resources"
    dest.mkdir(exist_ok=True)
    def start(module, arguments):
        if module != "qlora_train":
            raise ValueError(f"Unexpected decoder module {module}")
        env=dict(os.environ,PYTHONHASHSEED=str(replicate.SEED), TOKENIZERS_PARALLELISM="false",
                 OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1")
        subprocess.run([sys.executable,__file__,str(dest),*map(str,arguments)],env=env,cwd=ROOT,check=True)
    with patch.object(replicate, "run_module", start):
        replicate.train_or_generate("generate",work,base,"direct",False)


def decode(dest, arguments):
    sample = qwen.sample
    loader = qwen.load_model
    evaluator = qwen.evaluate
    startup = {}
    boundaries = {}
    previous = None
    ordinal = 0
    def timed(operation,*args,**kwargs):
        a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start = time.monotonic()
        a.record()
        value = operation(*args,**kwargs)
        b.record()
        b.synchronize()
        return value, dict(gpu_seconds=a.elapsed_time(b)/1000,wall_seconds=time.monotonic()-start)
    def timed_loader(*args,**kwargs):
        model, cost = timed(loader,*args,**kwargs)
        startup.update(cost)
        return model
    def timed_evaluation(*args, **kwargs):
        nonlocal previous
        previous=time.monotonic()
        boundaries["pre_generation_wall_s"]=previous-start
        result=evaluator(*args,**kwargs)
        now=time.monotonic()
        boundaries["last_batch_to_evaluator_exit_s"]=now-previous
        boundaries["evaluator_finished"]=now
        return result
    with (dest/"decoder-batches.jsonl").open("x") as stream:
        def timed_sample(model,tokenizer,prompt,args,seed,*,record_probs):
            nonlocal ordinal, previous
            values,cost = timed(sample,model,tokenizer,prompt,args,seed,record_probs=record_probs)
            ordinal += 1
            now=time.monotonic()
            cost["input_stream_wall_s"]=now-previous
            previous=now
            qwen.log_row(stream,dict(input_ordinal=ordinal,seed=seed,draws=len(values[0]),**cost))
            return values
        start = time.monotonic()
        with patch.object(qwen,"sample",timed_sample), patch.object(qwen,"load_model",timed_loader), patch.object(qwen,"evaluate",timed_evaluation), patch.object(sys,"argv",[qwen.__file__,*arguments]):
            qwen.main()
    end=time.monotonic()
    boundaries["post_generation_wall_s"]=end-boundaries.pop("evaluator_finished")
    qwen.write_json(dest/"decoder-setup.json",dict(model_loading=startup, invocation_wall_seconds=end-start,**boundaries))


def score(work):
    dest=work/"resources"
    dest.mkdir(exist_ok=True)
    baseline_options=os.environ.get("JAVA_TOOL_OPTIONS")
    with TemporaryDirectory(dir=work) as scratch, frontier_meter.meter(Path(scratch),replicate.RELEASE) as counts:
        previous=counts()
        origin=last=time.monotonic()
        line=oracle.line
        build=oracle.transfer_check.build
        def compile_transfer(*args,**kwargs):
            # javac's module-qualified launcher name contains a slash in some
            # JDKs. Meter the solver JVM created later by Worker, not javac.
            agent_options=os.environ.pop("JAVA_TOOL_OPTIONS")
            if baseline_options is not None:
                os.environ["JAVA_TOOL_OPTIONS"]=baseline_options
            try:
                return build(*args,**kwargs)
            finally:
                os.environ["JAVA_TOOL_OPTIONS"]=agent_options
        with (dest/"verifier-slots.jsonl").open("x") as stream:
            def timed_line(target,payload):
                nonlocal last,previous
                line(target,payload)
                if Path(target.name).name!="draws.jsonl":
                    return
                current=counts()
                now=time.monotonic()
                delta={k:v-previous[k] for k,v in current.items()}
                if any(v<0 for v in delta.values()):
                    raise ValueError("Native SAT counter decreased")
                qwen.log_row(stream,dict(input_key=payload["input_key"],ordinal=payload["ordinal"],
                                         wall_seconds=now-last,discovery=payload["discovery"],**delta))
                last,previous=now,current
            with patch.object(oracle,"line",timed_line), patch.object(oracle.transfer_check,"build",compile_transfer):
                replicate.score(work,"direct",False)
        final=counts()
        qwen.write_json(dest/"verifier-tail.json",dict(tail_counts={k:v-previous[k] for k,v in final.items()},
                                                     tail_wall_seconds=time.monotonic()-last,
                                                     scoring_invocation_seconds=time.monotonic()-origin))


def curves(work):
    dest=work/"resources"
    batches=list(replicate.jsonl(dest/"decoder-batches.jsonl"))
    generated=list(replicate.jsonl(work/"generated/direct/candidates.jsonl"))
    by_input=defaultdict(list)
    for slot in replicate.jsonl(dest/"verifier-slots.jsonl"):
        by_input[slot["input_key"]].append(slot)
    totals={k:Counter() for k in (1,4,8)}
    for i,(batch,gen) in enumerate(zip(batches,generated,strict=True),1):
        group=by_input.pop(gen["input_key"])
        if (batch["seed"]!=gen["seed"] or batch["input_ordinal"]!=i or batch["draws"]!=8 or
                [s["ordinal"] for s in group]!=list(range(1,9))):
            raise ValueError("Expected one timed eight-way batch with matching native slots")
        for k,counts in totals.items():
            counts.update(draws_exposed=k,draws_generated=8,
                          verified_pairs=sum(s["discovery"] for s in group[:k]), decoder_gpu_s=batch["gpu_seconds"],
                          decoder_wall_s=batch["wall_seconds"], input_stream_wall_s=batch["input_stream_wall_s"],
                          verification_wall_s=sum(s["wall_seconds"] for s in group[:k]))
            for key in frontier_meter.FIELDS:
                counts[key]+=sum(s[key] for s in group[:k])
    if len(batches)!=649 or by_input:
        raise ValueError("Incomplete full-cohort resource ledger")
    for values in totals.values():
        values["search_wall_s"]=values["input_stream_wall_s"]+values["verification_wall_s"]
    return dict(definition=("Every input was actually generated as one batch of eight. At each retained prefix the full "
                "eight-sample decode is charged. CUDA event times are elapsed stream intervals. Verification deltas "
                "include source/teacher preparation, native solving, normalization and cache hits. Startup for the "
                "scoring invocation is charged to the first slot. Input-stream wall time also captures prompt preparation "
                "and inter-batch ledger overhead. Search wall adds that interval to measured verification. Decoder "
                "setup and post-scoring tail are separate. "
                "The prefix sums describe measured batch costs and measured slot deltas, not a rerun with a smaller batch."),
                cutoffs=totals,decoder_setup=replicate.read(dest/"decoder-setup.json"),
                verifier_tail=replicate.read(dest/"verifier-tail.json"))


if __name__=="__main__":
    decode(Path(sys.argv[1]),sys.argv[2:])
