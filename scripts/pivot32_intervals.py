"""Resample entire held-out inputs, pairing each pivot run with its controls."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def input_counts(search, arm):
    path = search / arm / "draws.jsonl"
    if path.is_file():
        stream = path.open()
    else:
        stream = gzip.open(path.with_suffix(".jsonl.gz"), "rt")
    discoveries = {}
    attempts = {}
    with stream:
        for line in stream:
            draw = json.loads(line)
            key = draw["input_key"]
            attempts[key] = attempts.get(key, 0) + 1
            if attempts[key] != draw["ordinal"]:
                raise ValueError(f"Unexpected {arm} proposal order for {key}")
            found = discoveries.setdefault(key, set())
            if draw["discovery"]:
                candidate = draw["normalized_candidate"]
                if not candidate or candidate in found:
                    raise ValueError(f"Duplicate or missing {arm} discovery for {key}")
                found.add(candidate)
    if len(attempts) != 649 or set(attempts.values()) != {32}:
        raise ValueError(f"Incomplete {arm} budget")
    return {key: len(found) for key, found in discoveries.items()}


def compare(search):
    arms = ("hybrid", "always_root", "uniform")
    counts = {arm: input_counts(search, arm) for arm in arms}
    inputs = sorted(counts["hybrid"])
    if any(set(counts[arm]) != set(inputs) for arm in arms):
        raise ValueError("Unmatched inputs across arms")
    hybrid = np.array([counts["hybrid"][key] for key in inputs], dtype=np.int16)
    columns = {}
    for control in arms[1:]:
        baseline = np.array([counts[control][key] for key in inputs], dtype=np.int16)
        columns[control, "distinct_rewrites"] = hybrid - baseline
        columns[control, "inputs_with_a_discovery"] = (hybrid > 0).astype(int) - (baseline > 0)
    differences = np.column_stack(list(columns.values()))
    rng = np.random.default_rng(7493)
    iterations = 20000
    samples = []
    for start in range(0, iterations, 100):
        idx = rng.integers(len(inputs), size=(min(100, iterations - start), len(inputs)))
        samples.append(differences[idx].sum(axis=1))
    low, high = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    observed = differences.sum(axis=0)
    comparisons = {}
    for i, (control, metric) in enumerate(columns):
        results = comparisons.setdefault("hybrid_minus_" + control, {})
        results[metric] = {
            "difference": int(observed[i]),
            "percentile_95": [float(low[i]), float(high[i])],
        }
    return {"inputs": len(inputs), "seed": 7493, "input_resamples": iterations,
            "method": "Paired percentile bootstrap over the 649 inputs, conditional on this single run.",
            "comparisons": comparisons}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("search", type=Path, help="Search directory with raw or gzip-compressed arm ledgers")
    print(json.dumps(compare(cli.parse_args().search), indent=2))
