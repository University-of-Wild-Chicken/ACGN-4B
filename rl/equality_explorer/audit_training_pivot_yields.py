"""Independently recheck every credited training child, sampled other draws and menu keys."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from time import sleep


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open() as f:
        yield from map(json.loads,f)


def put(path, record):
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(record,sort_keys=True)+"\n")
    tmp.replace(path)


def pick(example, label, n):
    return int.from_bytes(sha256(f"{label}:{example}".encode()).digest(),"big") % n


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path,required=True)
    parser.add_argument("--measurements",type=Path,required=True)
    parser.add_argument("--native-auditor",type=Path,required=True)
    parser.add_argument("--follow",action="store_true")
    args=parser.parse_args()
    folder=args.measurements
    logs=folder/"pivot-yield-replay"
    logs.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location("independent_train_verifier",args.native_auditor)
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    protocol=folder/"pivot-yields.protocol.json"
    binding=digest(protocol)
    conf=json.loads(protocol.read_bytes())
    assert digest(args.bank)==conf["bank_sha256"]
    bank=list(rows(args.bank))
    prev=None
    with native.Checks() as checks:
        for i,p in enumerate(bank,1):
            k,example=p["input_key"],p["example_id"]
            path=folder/"pivot-yield-evidence"/(example+".json")
            out=logs/(example+".json")
            if args.follow:
                while not path.exists():
                    sleep(1)
            evidence=json.loads(path.read_bytes())
            if out.exists():
                assert json.loads(out.read_bytes())["source_sha256"]==digest(path)
                continue
            r=checks.records["train"][k]
            assert k not in checks.records["test"] and r["id"]==p["id"]
            assert r["source"]==p["source"] and checks.references(r,"train")[0]["normalized_sha256"]==p["normalized_source"]
            assert evidence["protocol_sha256"]==binding and evidence["example_id"]==example
            if prev != k:
                cache={}
                prev=k
            menu=evidence["menu"]
            if menu:
                text,expected=menu[pick(example,"audit-menu",len(menu))]
                try:
                    key=checks.norm.normalize(r["context"],text)["normalized_sha256"]
                except RuntimeError:
                    v=checks.strict.score(r["context"],r["source"],text)
                    if v["typed"] or v["status"]!="INVALID_PREDICATE":
                        raise
                    key=None
                assert key == expected
                menu_sample=dict(candidate=text,normalized_candidate=key)
            else:
                menu_sample=None
            draws=evidence["attempts"]
            negatives=[d for d in draws if not d["discovery"]]
            selected={d["ordinal"] for d in draws if d["discovery"]}
            if negatives:
                selected.add(negatives[pick(example,"audit-negative",len(negatives))]["ordinal"])
            replays=[]
            for d in draws:
                if d["ordinal"] not in selected:
                    continue
                text=d["candidate"]
                if text not in cache:
                    cache[text]=checks.verdict(r,text,"train")
                proof=cache[text]
                assert (proof["typed"],proof["reason"],proof["normalized_candidate"]) == (d["typed"],d["reason"],d["normalized_candidate"]), (example,d,proof)
                if d["discovery"]:
                    assert proof["normalized_candidate"] not in set(evidence["initial_exclusions"])
                replays.append(dict(ordinal=d["ordinal"],candidate_sha256=sha256(text.encode()).hexdigest(),**proof))
            put(out,dict(example_id=example,protocol_sha256=binding,source_sha256=digest(path),menu_sample=menu_sample,draws=replays))
            if i%100==0:
                print(f"Replayed native training credits and sampled negatives for {i}/{len(bank)} pivots",flush=True)
    summary=folder/"pivot-yields.report.json"
    if args.follow:
        while not summary.exists():
            sleep(1)
    bound=json.loads(summary.read_bytes())
    counts=Counter()
    index=folder/"pivot-yields.audit-index.jsonl"
    with index.with_suffix(".partial").open("w") as o:
        for p in bank:
            out=logs/(p["example_id"]+".json")
            result=json.loads(out.read_bytes())
            counts["menu_keys"]+=int(result["menu_sample"] is not None)
            counts["credits"]+=sum(d["reason"]=="discovery" for d in result["draws"])
            counts["other_draws"]+=sum(d["reason"]!="discovery" for d in result["draws"])
            print(json.dumps(dict(example_id=p["example_id"],audit_sha256=digest(out))),file=o)
    index.with_suffix(".partial").replace(index)
    assert counts["credits"]==bound["pivot_child_credits"] and bound["examples"]==len(bank)
    report=dict(complete=True,pivots=len(bank),counts=dict(counts),score_report_sha256=digest(summary),
                native_auditor_sha256=digest(args.native_auditor),scorer_sha256=digest(Path(native.native.__file__)),
                audit_code_sha256=digest(Path(__file__)),audit_index_sha256=digest(index))
    put(folder/"pivot-yields.native-audit.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
