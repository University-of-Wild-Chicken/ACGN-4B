"""Recount adjudicated yields and estimate paired uncertainty on the actual CPU residual."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_pivot32 import INPUTS, ROOT, file_hash, require, rows
from frontier_discoveries import interval, parent_clusters


ARMS = ("rloo-discoveries", "rloo-all", "escape-all")
STUDY = ROOT / "evidence/v3.6/full-menu-406"


def recount(study):
    schedule = {r["input_key"]: r for r in rows(INPUTS / "schedules/heldout.jsonl")}
    paths = {}

    def ledger(name):
        path = study / name
        paths[name] = file_hash(path)
        return rows(path)

    successful = {d["input_key"] for d in ledger("cpu-screen/draws.jsonl.gz") if d["discovery"]}
    successful.update(d["input_key"] for d in ledger("full-root/native.jsonl.gz") if d["decision"] == "verified")
    eligible = set(schedule) - successful
    humans = {k for k in eligible if schedule[k]["origin"] == "alloy4fun"}
    require(len(eligible) == 406 and len(humans) == 216, "Different residual inputs")

    surfaces, pairs = set(), {}
    for arm in ARMS:
        probes = Counter()
        credited = set()
        for d in ledger(f"{arm}/draws.jsonl.gz"):
            k = d["input_key"]
            require(k in eligible, "Nonresidual proposal")
            probes[k] += int(d["stage"] == "model")
            if d["discovery"]:
                pair = k, d["normalized_candidate"]
                require(pair[1] and pair not in credited, "Invalid credited pair")
                credited.add(pair)
                surfaces.add((*pair, d["candidate"]))
        require(set(probes) == eligible and Counter(probes.values()) == {12: 86, 13: 320},
                "Unexpected probe allocation")
        pairs[arm] = credited

    checked, refuted, inconclusive = set(), set(), set()
    for d in ledger("audit/stress.jsonl.gz"):
        pair = d["input_key"], d["normalized_candidate"]
        spelling = *pair, d["candidate"]
        require(spelling in surfaces and spelling not in checked, "Unexpected stressed spelling")
        checked.add(spelling)
        outcomes = d["checks"]
        if any(outcome.get("mismatch") is True for outcome in outcomes):
            refuted.add(pair)
        if any("mismatch" not in outcome for outcome in outcomes):
            inconclusive.add(pair)
    require(checked == surfaces, "Incomplete adjudication")

    # Derive clusters on the complete roster first. A synthetic can survive the CPU
    # screens even when its human parent was already solved.
    clusters = parent_clusters(schedule)
    samples = {}
    for label, keys in (("all", eligible), ("human", humans)):
        members = [[k for k in group if k in keys] for group in clusters]
        members = [group for group in members if group]
        require(sum(map(len, members)) == len(keys), "Incomplete cluster coverage")
        remaining = {arm: {(k, n) for k, n in found - refuted if k in keys} for arm, found in pairs.items()}
        counts = {
            arm: dict(rewrites=len(found), inputs_hit=len({k for k, _ in found}),
                      rewrites_with_inconclusive_stress=len(found & inconclusive))
            for arm, found in remaining.items()
        }
        samples[label] = dict(inputs=len(keys), parent_clusters=len(members), arms=counts,
                              escape_minus_rloo=interval(remaining["rloo-all"], remaining["escape-all"], members))
    return dict(method="Paired parent-cluster bootstrap of count differences. Keep eligible members and drop "
                       "empty clusters separately for each population. Remove a key in every arm on any "
                       "observed counterexample. Retain and flag inconclusive stress outcomes.",
                replicates=10000, seed=7493, populations=samples, input_sha256=paths)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=STUDY)
    result = recount(cli.parse_args().study)
    print(json.dumps(result, indent=2, sort_keys=True))
