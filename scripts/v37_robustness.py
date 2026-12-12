"""Post hoc sensitivity to Boolean identities, whole-source wrapping, long chains and costs."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from audit_pivot32 import canonical, file_hash, read, require, rows, write
from v37_audit_native import publish_rows, schedule
from v37_next_compare import HARD, ORIGINAL, FRESH, groups_for
from v37_next_native import PASS, seal, validate

OUT = HARD.parent / "hard-sensitivity"
ARMS = ("untuned", "rloo-all", "hard-a", "hard-b")
LABELS = [f"{s}/{a}" for s in FRESH for a in ARMS]
METRICS = (
    "filtered",
    "strict",
    "strict_human_direct",
    "strict_human_direct_hits",
    "old_miss_hit",
    "old_miss_strict_direct",
)
AXES = ("slots", "wall_s", "sat_calls", "cuda_stream_s")


def contains(tree, source):
    return tree == source or any(contains(c, source) for c in tree[1:])


def boolean_only(p, q):
    """Match identical binders, then treat opaque relational tests as independent atoms."""
    while p[0].startswith("qt:") and p[:-1] == q[:-1]:
        p, q = p[-1], q[-1]
    atoms = {}

    def encode(t):
        op = t[0]
        if op in {"NOT", "AND", "OR", "IFF", "IMPLIES"}:
            return op, [encode(x) for x in t[1:]]
        if op in {"NOT_IN", "NOT_EQUALS", "NO"}:
            inverse = {"NOT_IN": "IN", "NOT_EQUALS": "EQUALS", "NO": "SOME"}
            return "NOT", [encode([inverse[op], *t[1:]])]
        return "ATOM", atoms.setdefault(canonical(t), len(atoms))

    left, right = encode(p), encode(q)
    if len(atoms) > 16:
        return None
    width = 2 ** len(atoms)
    full = (1 << width) - 1
    patterns = [(full // ((1 << (2**i)) + 1)) for i in range(len(atoms))]

    def table(expr):
        op, children = expr
        if op == "ATOM":
            return patterns[children]
        values = list(map(table, children))
        if op == "NOT":
            return full ^ values[0]
        if op == "IFF":
            return full ^ (values[0] ^ values[1])
        if op == "IMPLIES":
            return (full ^ values[0]) | values[1]
        bits = full if op == "AND" else 0
        for term in values:
            bits = (bits & term) if op == "AND" else (bits | term)
        return bits

    return table(left) == table(right)


def paired(groups, table, m):
    rng = np.random.default_rng(7493)
    n = len(groups)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(np.float64)
    by_arm = {
        a: np.array(
            [
                [sum(table[f"{s}/{a}"][k][m] for k in group) for group in groups]
                for s in FRESH
            ]
        )
        for a in ARMS
    }
    result = {}
    for name, arr in [
        *by_arm.items(),
        *((f"hard-b minus {a}", by_arm["hard-b"] - by_arm[a]) for a in ARMS[:-1]),
    ]:
        dist = weights @ arr.mean(axis=0)
        result[name] = dict(
            estimate=float(arr.sum(axis=1).mean()),
            per_seed=arr.sum(axis=1).tolist(),
            interval95=np.percentile(dist, [2.5, 97.5]).tolist(),
            parents=n,
        )
    return result


def curves():
    events = {
        r["label"]: r
        for r in rows(HARD / "audit/resource-curves.jsonl.gz")
        if r["label"] in LABELS
    }
    require(set(events) == set(LABELS), "Missing cost trace")
    result = {}
    for axis in AXES:
        cap = min(r["total"][axis] for r in events.values())
        values = []
        for pct in range(101):
            budget = cap * pct / 100
            point = {}
            for a in ARMS:
                data = []
                for s in FRESH:
                    path = events[f"{s}/{a}"]["clean"][axis]
                    ix = bisect_right(path, budget + 1e-9, key=lambda x: x[0])
                    data.append(path[ix - 1][1] if ix else [0, 0, 0])
                point[a] = dict(
                    zip(["filtered", "inputs", "human_hits"], map(mean, zip(*data)))
                )
            values.append(dict(cap=budget, outcomes=point))
        result[axis] = values
    return result


def calculate():
    keys = {
        r["input_key"]
        for r in read(HARD.parent / "full-menu-multiseed/handoff.json")["allocation"]
    }
    subjects = {k: r for k, r in schedule().items() if k in keys}
    miss = {r["input_key"] for r in read(ORIGINAL / "unreached-human.json")}
    parents = groups_for(subjects)
    old = [[k] for k in sorted(miss)]
    quality = {
        (r["input_key"], r["candidate"]): r
        for r in rows(HARD / "audit/quality.jsonl.gz")
        if r["nontrivial"]
    }
    sensitivity = {}
    for r in rows(HARD / "audit/stress.jsonl.gz"):
        key = r["input_key"], r["candidate"]
        if key not in quality:
            continue
        p, q = r["source_tree"], r["candidate_tree"]
        flags = []
        if contains(q, p) or contains(p, q):
            flags.append("whole_endpoint")
        value = boolean_only(p, q)
        if value is not False:
            flags.append("boolean" if value else "truth_table_limit")
        sensitivity[key] = flags
    table = {label: {k: Counter() for k in keys} for label in LABELS}
    marked = []
    for r in rows(HARD / "audit/pairs.jsonl.gz"):
        if r["pooled_stress"] not in PASS:
            continue
        k = r["input_key"]
        for label, t in r["arms"].items():
            if label not in table:
                continue
            h = table[label][k]
            if k in miss:
                h["old_miss_hit"] = 1
            exact = k, t["candidate"]
            if exact not in quality:
                continue
            h["filtered"] += 1
            flags = sensitivity[exact]
            marked.append(
                dict(
                    input_key=k,
                    normalized_candidate=r["normalized_candidate"],
                    candidate=t["candidate"],
                    label=label,
                    stage=t["stage"],
                    extra_exclusions=flags,
                )
            )
            if flags:
                continue
            h["strict"] += 1
            if t["stage"] == "model" and subjects[k]["origin"] == "alloy4fun":
                h["strict_human_direct"] += 1
                h["strict_human_direct_hits"] = 1
                if k in miss:
                    h["old_miss_strict_direct"] = 1
    base = read(HARD / "audit/summary.json")["runs"]
    for label, t in table.items():
        require(
            sum(c["filtered"] for c in t.values()) == base[label]["clean"],
            "Lost filtered key",
        )
    estimates = {
        m: paired(old if m.startswith("old_miss") else parents["human" in m], table, m)
        for m in METRICS
    }
    union = {
        a: {
            m: len({k for s in FRESH for k, v in table[f"{s}/{a}"].items() if v[m]})
            for m in ("old_miss_hit", "old_miss_strict_direct")
        }
        for a in ARMS
    }
    return dict(estimates=estimates, distinct_old_misses_across_three=union), marked


def main(publish):
    validate(HARD)
    validate(ORIGINAL)
    design = dict(
        post_hoc=True,
        source=file_hash(Path(__file__)),
        arms=list(ARMS),
        seeds=list(FRESH),
        parent_studies={s.name: file_hash(s / "SHA256SUMS") for s in (HARD, ORIGINAL)},
        adapters=read(HARD / "audit/summary.json")["adapters"],
        rule="Remove whole-endpoint containment, purely propositional identities beneath identical outer binder prefixes, and truth tables with >16 independent atoms. Direct human coverage counts one per original input. No new SAT or model calls.",
        uncertainty="Paired bootstrap of eligible human parents, fixing all three seeds and four policies, 10000 resamples, RNG 7493.",
        costs="At each common percentage of the smallest observed final budget over 12 runs, read only cumulative events already reached. No interpolation.",
    )
    if publish:
        OUT.mkdir(exist_ok=True)
        require(not (OUT / "SHA256SUMS").exists(), "Already sealed")
        write(OUT / "design.json", design)
    else:
        validate(OUT)
        require(read(OUT / "design.json") == design, "Plan drift")
    summary, marks = calculate()
    costs = curves()
    if publish:
        write(OUT / "summary.json", summary)
        write(OUT / "resource-curves.json", costs)
        publish_rows(OUT / "spelling-flags.jsonl.gz", marks)
        seal(OUT)
    require(
        read(OUT / "summary.json") == summary
        and read(OUT / "resource-curves.json") == costs
        and list(rows(OUT / "spelling-flags.jsonl.gz")) == marks,
        "Different sensitivity results",
    )
    print(summary["distinct_old_misses_across_three"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish", action="store_true")
    main(cli.parse_args().publish)
