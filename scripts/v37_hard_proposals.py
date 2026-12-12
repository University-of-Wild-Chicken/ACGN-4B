"""Offline, training-only Qwen proposals for independent expert selection."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import time
from types import SimpleNamespace

from audit_pivot32 import ROOT, file_hash, read, require, rows, write
from multiseed_ledger import derive
from rl.equality_explorer.hybrid_neural import prompt_digest
from v37_audit_native import STUDY, publish_rows
from v37_embargo import scoped
from v37_hard_screen import OUT as SCREEN, load_curriculum
from v37_model import validated_index
from v37_next_native import seal, validate
from v37_next_search import search_settings, untuned_policy

OUT = STUDY.parent / "hard-proposals"
SEEDS = (18731, 18732, 18733)
GROUP = 8
BATCH = 8


def stratified(data, dead, other, namespace):
    """Hash order within strata. Exclude superficial cross-family source matches too."""
    groups = defaultdict(list)
    held_bare = {v["source"] for v in read(STUDY / "menus/references.json").values()}
    used = set()

    def rank(r):
        return sha256((namespace + "/" + r["input_key"]).encode()).hexdigest()

    for row in sorted(data, key=rank):
        key = scoped(row, row["source_norm"])
        if (
            row["status"] not in {"dead", "multihop"}
            or key in used
            or row["source_norm"] in held_bare
        ):
            continue
        used.add(key)
        groups[row["status"], row["origin"]].append(row)
    result = []
    for status, num in [("dead", dead), ("multihop", other)]:
        for origin in ["alloy4fun", "synthetic"]:
            result.extend(groups[status, origin][: num // 2])
    omitted = dead + other - len(result)
    keys = {r["input_key"] for r in result}
    fallback = [
        r
        for (s, _), group in groups.items()
        if s == "dead" or other
        for r in group
        if r["input_key"] not in keys
    ]
    result += sorted(fallback, key=rank)[:omitted]
    require(
        len(result) == dead + other
        and len(set(r["input_key"] for r in result)) == len(result),
        "Insufficient distinct training inputs",
    )
    return sorted(result, key=rank)


def preregistration(subset):
    return dict(
        seeds=SEEDS,
        draws=GROUP,
        number_of_inputs=len(subset),
        batch=BATCH,
        adapter_sha256=None,
        search=search_settings(),
        source_sha256=file_hash(Path(__file__)),
        screen_sha256=file_hash(SCREEN / "SHA256SUMS"),
        population="96 dead and 32 multihop training inputs, half human per stratum when available. Fill shortfalls with hash-ordered hard inputs. Remove duplicate contextual normal forms and bare source matches to the test set.",
        procedure="Untuned NF4 Qwen. Same frozen BM25 prompt, all sampled bodies blocked independently for each input and seed, no promotion. These strings are proposals only. Expert selection must recheck all positive targets.",
        allocation=[
            {f: r[f] for f in ("id", "input_key", "origin", "status")} for r in subset
        ],
    )


def replay(subset):
    seen = defaultdict(set)
    lookup = {r["input_key"]: r for r in subset}
    meta = read(OUT / "model.json")
    stops = set(meta["eos_ids"])
    for r in rows(OUT / "candidates.jsonl.gz"):
        k, s, q = r["input_key"], r["seed"], r["ordinal"]
        require(
            k in lookup and s in SEEDS and r["id"] == lookup[k]["id"],
            "Unregistered source",
        )
        g = r["generation"]
        paths = seen[s, k]
        require(
            q == len(paths) + 1
            and g["model_ordinal"] == q
            and g["candidate"] == r["candidate"]
            and g["seed"] == derive(s, "frontier-bm25-v1", k, q)
            and g["blocked_tokens_sha256"] == prompt_digest(sorted(paths))
            and g["sampled_source_slots"] == list(range(1, q))
            and g["known_pivots"] == 0
            and g["blocked_token_sequences"] == q - 1,
            "Incorrect path history",
        )
        ids = tuple(g["token_ids"])
        body = ids[:-1] if g["stopped"] else ids
        require(
            ids
            and len(ids) <= 96
            and (ids[-1] in stops) == g["stopped"]
            and (g["stopped"] or len(ids) == 96)
            and not stops.intersection(body)
            and body not in paths,
            "Repeated body or wrong cap",
        )
        paths.add(body)
    require(
        len(seen) == len(subset) * len(SEEDS)
        and all(len(g) == GROUP for g in seen.values()),
        "Missing groups",
    )
    return dict(
        inputs=len(subset),
        proposals=sum(map(len, seen.values())),
        input_status=Counter(r["status"] for r in subset),
        origin=Counter(r["origin"] for r in subset),
        distinct_token_bodies_per_group=GROUP,
    )


def run(base):
    start = time.monotonic()
    subset = stratified(load_curriculum(), 96, 32, "teacher-v1")
    plan = preregistration(subset)
    if base is None:
        validate(OUT)
        require(
            read(OUT / "design.json") == dict(plan, seeds=list(SEEDS))
            and read(OUT / "summary.json") == replay(subset),
            "Drift",
        )
        return
    OUT.mkdir(parents=True, exist_ok=True)
    require(not (OUT / "SHA256SUMS").exists(), "Already sealed")
    write(OUT / "design.json", plan)
    index, bank = validated_index(STUDY)
    config = SimpleNamespace(
        base=base.resolve(),
        condition="frontier",
        search_seed=SEEDS[0],
        exclusion="all-sampled",
    )
    policy, meta = untuned_policy(
        config, index, bank["build_report"]["index_sha256"], start
    )
    write(OUT / "model.json", meta)
    curves = []

    def generate():
        cuda = meta["startup_gpu_s"]
        draws = 0
        for seed in SEEDS:
            policy.search_seed = seed
            policy.sampled.clear()
            for ix in range(0, len(subset), BATCH):
                batch = subset[ix : ix + BATCH]
                for ordinal in range(1, GROUP + 1):
                    res = policy.generate_many(
                        [(r, [], None, ordinal, ordinal) for r in batch]
                    )
                    for r, g in zip(batch, res, strict=True):
                        draw = dict(
                            id=r["id"],
                            input_key=r["input_key"],
                            ordinal=ordinal,
                            candidate=g["candidate"],
                            seed=seed,
                            generation=g,
                        )
                        policy.observe(
                            dict(draw, stage="model", normalized_candidate=None)
                        )
                        draws += 1
                        cuda += g["gpu_s"]
                        yield draw
                    curves.append(
                        dict(
                            draws=draws,
                            wall_s=time.monotonic() - start,
                            cuda_stream_s=cuda,
                            sat_calls=0,
                        )
                    )
                print(
                    f"Train-only seed {seed}, {ix + len(batch)}/{len(subset)}, {draws} total",
                    flush=True,
                )

    publish_rows(OUT / "candidates.jsonl.gz", generate())
    write(OUT / "resource-curves.json", curves)
    write(OUT / "summary.json", replay(subset))
    seal(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    run(parser.parse_args().base)
