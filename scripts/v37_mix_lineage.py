"""Post-search check of first probes and cross-policy provenance on verified mixed discoveries."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from audit_pivot32 import file_hash, read, require, rows, write
from v37_mix_search import ARM, MIX, MEMBERS, SEEDS
from v37_next_native import validate


def events(seed, arm):
    folder = MIX.parent / arm / f"seed-{seed}" / arm
    validate(folder)
    return rows(folder / "draws.jsonl.gz")


def opening(g):
    return {
        f: g[f]
        for f in (
            "seed",
            "prompt_sha256",
            "blocked_tokens_sha256",
            "padded_width",
            "batch_size",
            "decoder_batch",
            "token_ids",
            "stopped",
        )
    }


def provenance(seed):
    solo = {
        a: {d["input_key"]: opening(d["generation"]) for d in events(seed, a) if d["model_ordinal"] == 1}
        for a in MEMBERS
    }
    paths = {}
    hits = {}
    counts = Counter()
    for d in events(seed, ARM):
        key = d["input_key"]
        chain = paths[key, d["parent_slot"]] if d["parent_slot"] else ()
        if d["stage"] == "model":
            g = d["generation"]
            actor = g["policy_arm"]
            if g["model_ordinal"] == 1:
                counts.update(openings=1, matched=int(opening(g) == solo[actor][key]))
            if g["conditioning_parent_slot"]:
                require(g["conditioning_parent_slot"] == d["parent_slot"], "Wrong conditioning parent")
                counts["conditioned"] += 1
                if chain and chain[-1] in MEMBERS and chain[-1] != actor:
                    counts["other_model_pivot"] += 1
            chain = (*chain, actor)
        else:
            chain = (*chain, "mutation")
        if d["discovery"]:
            paths[key, d["ordinal"]] = chain
            hits[key, d["normalized_candidate"]] = chain
    require(counts["openings"] == 409, "Missing opening draws")
    return hits, dict(counts)


def compute():
    archive = MIX / "comparison"
    validate(archive)
    summary = read(archive / "summary.json")
    paths, checks = {}, {}
    for s in SEEDS:
        paths[str(s)], checks[str(s)] = provenance(s)
    ever = defaultdict(set)
    solo = set()
    for r in rows(archive / "novelty.jsonl.gz"):
        s, a = r["label"].split("/")
        pair = r["input_key"], r["normalized_candidate"]
        if a != ARM:
            solo.add(pair)
        elif r["strict_outside"]:
            chain = paths[s][pair]
            sources = set(chain).intersection(MEMBERS)
            require(
                r["model_policy"] in sources and len(chain) == len(r["ancestors"]) + 1,
                "Attribution drift",
            )
            if len(sources) == 2:
                ever[pair].add("both_on_one_path")
            ever[pair].add("direct" if r["direct"] else "descendant")
    unique = ever.keys() - solo
    require(
        len(ever) == summary["unions"][ARM]["strict_outside"]["pairs"]
        and len(unique)
        == summary["overlap"]["combined_solo"]["strict_outside"]["mix_absent_from_any_solo"],
        "Strict union changed",
    )

    def panel(keys):
        return dict(
            pairs=len(keys),
            ever_direct=sum("direct" in ever[p] for p in keys),
            both_on_one_path=sum("both_on_one_path" in ever[p] for p in keys),
        )

    return dict(
        exploratory=True,
        script_sha256=file_hash(Path(__file__)),
        comparison_sha256=file_hash(archive / "SHA256SUMS"),
        checks=checks,
        all_strict=panel(ever),
        strict_absent_from_all_solo_hits=panel(unique),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--publish", action="store_true")
    target = MIX / "lineage.json"
    result = compute()
    if cli.parse_args().publish:
        require(not target.exists() and not (MIX / "SHA256SUMS").exists(), "Already sealed")
        write(target, result)
    require(result == read(target), "Lineage recount changed")
    print(result)
