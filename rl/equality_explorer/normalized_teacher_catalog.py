"""Normalize each previously resolved teacher in one selected split with provenance checks."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import threading
from .rewrite_normalizer import file_hash, RewriteNormalizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--prior-run", required=True, type=Path)
    p.add_argument("--source-root", required=True, type=Path)
    p.add_argument("--split", choices=["train","test"], required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    def load(path):
        return json.loads(path.read_text())
    def read(path):
        with path.open() as f:
            yield from map(json.loads,f)
    folder = args.run / "normalizer"
    strict = Path(load(args.run/"protocol.json")["parent_run"])
    data = strict/"data/examples.jsonl"
    prior = args.prior_run/"teachers"
    expected = load(prior/(args.split+"-report.json"))
    old_catalog = prior/(args.split+".jsonl")
    if not expected["complete"] or file_hash(old_catalog)!=expected["catalog_sha256"] or file_hash(data)!=expected["data_sha256"]:
        raise ValueError("Prior dataset or teacher catalog changed")
    records = {r["id"]:r for r in read(data) if r["split"] == args.split}
    teachers = list(read(old_catalog))
    if set(records)!={r["id"] for r in teachers} or len(records)!=len(teachers):
        raise ValueError("Teacher and input identities differ")
    services, local = [], threading.local()
    def convert(row):
        if not hasattr(local,"service"):
            local.service = RewriteNormalizer(folder,args.source_root)
            services.append(local.service)
        sample=records[row["id"]]
        if (row["split"],row["source"],row["teacher"]) != (sample["split"],sample["source"],sample["target"]):
            raise ValueError("Teacher provenance changed")
        s=local.service.normalize(sample["context"],row["source"])
        t=local.service.normalize(sample["context"],row["teacher"])
        if (s["ast_sha256"],t["ast_sha256"]) != (row["source_ast_sha256"],row["candidate_ast_sha256"]):
            raise ValueError(f"Resolved teacher AST changed at {row['id']}")
        return dict(row,normalized_source_sha256=s["normalized_sha256"],normalized_candidate_sha256=t["normalized_sha256"],
                    source_normalization=s,teacher_normalization=t)
    path=folder/(args.split+".jsonl")
    temporary=path.with_suffix(".tmp")
    keys=defaultdict(set)
    normalized_inputs=set()
    try:
        with temporary.open("x") as stream, ThreadPoolExecutor(args.workers) as pool:
            for i,row in enumerate(pool.map(convert,teachers),1):
                print(json.dumps(row,sort_keys=True),file=stream)
                keys[row["input_key"]].add(row["normalized_candidate_sha256"])
                normalized_inputs.add((row["input_key"],row["normalized_source_sha256"]))
                if not i%500:
                    stream.flush()
                    print(i,flush=True)
    finally:
        for service in services:
            service.close()
    if len(normalized_inputs)!=len(keys):
        raise ValueError("Normalization differs for identical source namespace")
    temporary.replace(path)
    result=dict(complete=True,split=args.split,catalog_sha256=file_hash(path),input_keys=len(keys), rows=len(teachers),
                distinct_teacher_pairs=sum(map(len,keys.values())),data_sha256=file_hash(data),prior_catalog_sha256=file_hash(old_catalog),
                normalizer_sha256=file_hash(folder/"build.json"),normalizer_build_sha256=file_hash(folder/"build.json"),
                normalizer_catalog_code_sha256=file_hash(Path(__file__)))
    (folder/(args.split+"-report.json")).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(result,flush=True)

if __name__=="__main__":
    main()
