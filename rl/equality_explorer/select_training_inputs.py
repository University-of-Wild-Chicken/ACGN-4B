"""Write the final allowlisted prompt file and hash-only reward registry in a preprocessing process."""
import argparse
import json
from pathlib import Path

from .train import file_hash


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        yield from map(json.loads,stream)


def prepare(run):
    selection, blind = run/"selection", run/"blind"
    receipt = read(selection/"report.json")
    indexes = selection/"selected.jsonl"
    if (not receipt["complete"] or receipt.get("cross_input_witness_exclusion") is not True
            or file_hash(indexes)!=receipt["selected_sha256"]):
        raise ValueError("Unsealed blind selection")
    ids={}
    for item in rows(indexes):
        if set(item)!={"id","input_key"} or item["id"] in ids:
            raise ValueError("Invalid or repeated selection row")
        ids[item["id"]]=item["input_key"]
    keys=set(ids.values())
    if len(keys)!=len(ids) or not keys:
        raise ValueError("No selected prompts or duplicate input keys")
    projection=read(blind/"report.json")
    all_inputs, all_exclusions = blind/"inputs.jsonl", blind/"reward-exclusions.jsonl"
    if (projection["complete"] is not True or file_hash(all_inputs)!=projection["inputs_sha256"]
            or file_hash(all_exclusions)!=projection["exclusions_sha256"]):
        raise ValueError("Blind source projection changed")
    selected_inputs, exclusions = blind/"selected-inputs.jsonl",blind/"selected-reward-exclusions.jsonl"
    seen_ids=set()
    seen_keys=set()
    teacher_pairs=0
    with selected_inputs.open("x") as stream:
        for item in rows(all_inputs):
            if item["id"] not in ids:
                continue
            if ids[item["id"]]!=item["input_key"] or item["id"] in seen_ids:
                raise ValueError("Input identity mismatch")
            seen_ids.add(item["id"])
            print(json.dumps(item,sort_keys=True),file=stream)
    with exclusions.open("x") as stream:
        for item in rows(all_exclusions):
            if item["input_key"] not in keys:
                continue
            if item["input_key"] in seen_keys:
                raise ValueError("Duplicate reward exclusion row")
            seen_keys.add(item["input_key"])
            teacher_pairs+=len(item["normalized_teacher_sha256"])
            print(json.dumps(item,sort_keys=True),file=stream)
    if seen_ids!=set(ids) or seen_keys!=keys:
        raise ValueError("Incomplete selected projection")
    receipt=dict(projection,selected_sha256=receipt["selected_sha256"],records=len(ids),unique_inputs=len(keys),distinct_teacher_pairs=teacher_pairs,
                 inputs_sha256=file_hash(selected_inputs),exclusions_sha256=file_hash(exclusions),
                 original_blind_report_sha256=file_hash(blind/"report.json"),
                 selection_report_sha256=file_hash(selection/"report.json"),source_sha256=file_hash(Path(__file__)))
    (blind/"selected-report.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    prepare(parser.parse_args().run)
