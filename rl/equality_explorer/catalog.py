"""Collect model-selected bounded equalities outside the current CanDis comparisons."""
import argparse
from collections import Counter
import json
from pathlib import Path


def rows(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def write_catalog(run, output):
    examples = {r["id"]: r for r in rows(run / "data/examples.jsonl")}
    checks = {(r["context"], r["source"], r["candidate"]): r for r in rows(run / "transfer/results.jsonl")}
    checkpoint = json.loads((run / "model/report.json").read_text())["checkpoint_sha256"]
    catalog = {}
    for draw in rows(run / "holdout/rollouts.jsonl"):
        verification = draw["verification"]
        mode = draw["mode"]
        if mode not in {"open", "menu"} or not verification["accepted"]:
            continue
        if verification["canonical_equal"] is not False or verification["command_rules"]:
            continue
        example = examples[draw["id"]]
        pair = checks[(example["context"], example["source"], draw["candidate"])]
        outcomes = pair["checks"]
        if {check["scope"] for check in outcomes} != {4, 5} or not all(
            check["status"] == "BOUNDED_EQUIVALENT" for check in outcomes
        ):
            continue
        # Two spellings of the same resolved candidate in this exact prompt
        # contribute one conjecture. Keep the bound checks for the displayed spelling.
        key = (draw["id"], verification["candidate_ast_sha256"])
        entry = catalog.get(key)
        if entry is None:
            entry = dict(input_id=draw["id"], origin=example["origin"], group=example["group"],
                         context=example["context"], source=example["source"], candidate=draw["candidate"],
                         source_canonical=verification["source_canonical"],
                         candidate_canonical=verification["candidate_canonical"],
                         candidate_ast_sha256=verification["candidate_ast_sha256"],
                         scope3_reward=verification["reward"], rewarder_score=verification["rewarder_score"],
                         command_rules=verification["command_rules"], transfer_id=pair["id"],
                         larger_scope_checks=outcomes, checkpoint_sha256=checkpoint,
                         proposal_modes=[], draws=0)
            catalog[key] = entry
        if mode not in entry["proposal_modes"]:
            entry["proposal_modes"].append(mode)
        entry["draws"] += 1
    entries = sorted(catalog.values(), key=lambda r: ("open" not in r["proposal_modes"],
                                                      r["origin"] != "alloy4fun",
                                                      len(r["source"]) + len(r["candidate"]), r["input_id"]))
    with output.open("x") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, sort_keys=True) + "\n")
    return dict(distinct_prompt_candidate_asts=len(entries), inputs=len({x["input_id"] for x in entries}),
                by_origin=dict(Counter(x["origin"] for x in entries)),
                by_proposal_mode=dict(Counter(m for x in entries for m in x["proposal_modes"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_catalog(args.run, args.output), indent=2))
