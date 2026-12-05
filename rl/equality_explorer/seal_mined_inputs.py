"""Publish selected input IDs after removing source predicates that expose another input's witness."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".part")
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    tmp.replace(path)


def seal(run, previous):
    public, private = run/"selection", run/"mining"
    report = json.loads((private/"raw-report.json").read_text())
    preselection = private/"qualified-inputs.jsonl"
    witness_path = private/"witnesses.jsonl"
    if (not report["complete"] or report["selected_sha256"]!=digest(preselection)
            or report["witness_ledger_sha256"]!=digest(witness_path)):
        raise ValueError("Unverified mining preselection")
    sys.path.insert(0, str(previous/"source"))
    sys.path.insert(0, str(previous/"audit"))
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
    from recipe.discovery_audit import normalized_source
    cfg = json.loads((previous/"control/model/report.json").read_text())["configuration"]
    subjects={}
    origins={}
    groups={}
    owners=defaultdict(set)
    raw_normalized=defaultdict(set)
    with RewriteNormalizer(previous/"normalizer",cfg["source_root"]) as norm, (private/"alpha-witnesses.jsonl").open("x") as stream:
        for w in rows(witness_path):
            key=w["input_key"]
            canon=normalized_source(w)
            schema=canon["alpha_context"]
            schema_key=sha256(schema.encode()).hexdigest()
            src=(schema_key,norm.normalize(schema,canon["alpha_source"])["normalized_sha256"])
            witness=(schema_key,norm.normalize(schema,canon["alpha_candidate"])["normalized_sha256"])
            if subjects.setdefault(key,src)!=src:
                raise ValueError("Input identity changed in the canonical declaration namespace")
            subjects[key]=src
            owners[witness].add(key)
            origins[key]=w["origin"]
            groups[key]=w["group"]
            raw_normalized[key].add(w["normalization"]["normalized_sha256"])
            print(json.dumps(dict(input_key=key,candidate_ast_sha256=w["verdict"]["candidate_ast_sha256"],
                canonical_context_sha256=schema_key,normalized_alpha_source=src[1],normalized_alpha_witness=witness[1]),sort_keys=True),file=stream)
    eligible=list(rows(preselection))
    if subjects.keys()!={s["input_key"] for s in eligible}:
        raise ValueError("Incomplete witness owner coverage")
    removals=[]
    selected=[]
    for row in eligible:
        if set(row)!={"id","input_key"}:
            raise ValueError("Unexpected trainer-facing fields")
        k=row["input_key"]
        other_owners=owners[subjects[k]]-{k}
        if other_owners:
            removals.append(dict(**row,witness_input_owners=sorted(other_owners),canonical_context_sha256=subjects[k][0],
                                 normalized_alpha_source=subjects[k][1]))
        else:
            selected.append(row)
    if not selected or any(owners[subjects[row["input_key"]]]-{row["input_key"]} for row in selected):
        raise ValueError("Unsafe or empty selection")
    excluded_file=private/"removed-cross-input-sources.jsonl"
    with excluded_file.open("x") as stream:
        for r in removals: print(json.dumps(r,sort_keys=True),file=stream)
    safe=public/"selected.jsonl"
    with safe.open("x") as stream:
        for r in selected: print(json.dumps(r,sort_keys=True),file=stream)
    def tally(by, items):
        return dict(Counter(by[r["input_key"]] for r in items))
    output=dict(report,selected_inputs=len(selected),selected_sha256=digest(safe),selected_by_origin=tally(origins,selected),
                selected_by_group=tally(groups,selected),qualified_before_cross_input_filter=len(eligible),
                cross_input_witness_exclusion=True,removed_cross_input_sources=len(removals),
                qualified_before_cross_input_by_origin=tally(origins,eligible),qualified_before_cross_input_by_group=tally(groups,eligible),
                selected_normalized_pairs=sum(len(raw_normalized[r["input_key"]]) for r in selected),
                preselection_sha256=digest(preselection),alpha_witnesses_sha256=digest(private/"alpha-witnesses.jsonl"),
                removed_sources_sha256=digest(excluded_file),raw_report_sha256=digest(private/"raw-report.json"),
                sealing_source_sha256=digest(Path(__file__)))
    save(private/"report.json",output)
    summary={k:output[k] for k in ("complete","selected_sha256","selected_inputs","train_input_count","proposal_slots",
             "dataset_sha256","normalizer_sha256","split","seed","draws_per_input","max_replacement_tokens","cross_input_witness_exclusion")}
    save(public/"report.json",summary)
    print(f"Published {len(selected)} IDs after excluding {len(removals)} cross-input witness aliases.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",required=True,type=Path)
    parser.add_argument("--previous",required=True,type=Path)
    args=parser.parse_args()
    seal(args.run.resolve(),args.previous.resolve())
