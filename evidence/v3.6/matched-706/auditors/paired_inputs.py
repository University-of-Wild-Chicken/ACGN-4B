#!/usr/bin/env python3
"""Paired descriptive input-bootstrap intervals conditional on the sampled completions and training seed."""
import argparse
from itertools import combinations
from pathlib import Path
import json
import hashlib
import numpy as np

ARMS = ("untuned", "direct", "sft_rlvr", "uniform")


def summarize(x):
    # x is [resamples, arms, metrics]. Each resample uses all eight draws of a selected input.
    rates = np.divide(
        x[:, :, 1], x[:, :, 0], out=np.full(x[:, :, 1].shape, np.nan), where=x[:, :, 0] > 0
    )
    return np.stack([100 * rates, x[:, :, 2]], axis=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resamples", type=int, default=20000)
    p.add_argument("--seed", type=int, default=7493)
    a = p.parse_args()
    assert a.resamples > 0
    recipe = json.loads((a.work / "recipe.json").read_bytes())
    n = recipe["heldout_inputs"]
    matrix = np.zeros((n, len(ARMS), 3), dtype=np.int64)
    ordered = None
    hashes = {}
    for j, arm in enumerate(ARMS):
        file = a.work / "scored" / arm / "draws.jsonl"
        data = file.read_bytes()
        hashes[arm] = hashlib.sha256(data).hexdigest()
        draws = [json.loads(t) for t in data.splitlines()]
        assert len(draws) == n * 8
        ids = []
        for i in range(n):
            chunk = draws[8 * i : 8 * i + 8]
            ids.append(chunk[0]["input_key"])
            assert all(
                t["input_key"] == ids[-1] and t["ordinal"] == k for k, t in enumerate(chunk, 1)
            )
            matrix[i, j] = [
                sum(t["verification"]["typed"] for t in chunk),
                sum(t["typed_repeat"] for t in chunk),
                sum(t["discovery"] for t in chunk),
            ]
        if ordered is None:
            ordered = ids
        assert ordered == ids and len(set(ids)) == n
    rng = np.random.default_rng(a.seed)
    samples = []
    for off in range(0, a.resamples, 128):
        idx = rng.integers(0, n, (min(128, a.resamples - off), n))
        samples.append(summarize(matrix[idx].sum(1)))
    s = np.concatenate(samples)
    point = summarize(matrix.sum(0)[None, :, :])[0]
    pairs = {}
    for j, k in combinations(range(len(ARMS)), 2):
        differences = s[:, j] - s[:, k]
        d = point[j] - point[k]
        metrics = {}
        for col, name in enumerate(
            [
                "typed_repeat_percentage_point_difference",
                "discoveries_difference_at_fixed_cohort_size",
            ]
        ):
            vals = differences[:, col]
            finite = vals[np.isfinite(vals)]
            assert len(finite) > 0 and np.isfinite(d[col])
            metrics[name] = dict(
                observed=float(d[col]),
                percentile_95=np.percentile(finite, [2.5, 97.5]).tolist(),
                finite_resamples=len(finite),
            )
        pairs[f"{ARMS[j]}_minus_{ARMS[k]}"] = metrics
    ret = dict(
        method="Paired nonparametric percentile bootstrap with replacement over whole inputs, resampling all arms and all eight draws together. Discovery totals are the sum of per-input distinct discoveries with multiplicity for sampled inputs. Intervals quantify sensitivity to the mix of observed inputs. They do not measure training-seed or repeated-decoding variance, and do not adjust for multiple comparisons.",
        inputs=n,
        resamples=a.resamples,
        seed=a.seed,
        arms=list(ARMS),
        ledger_sha256=hashes,
        pairs=pairs,
    )
    a.output.write_text(json.dumps(ret, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
