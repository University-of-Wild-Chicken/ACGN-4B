"""Verify problem-family and normalized-input separation before retrieval or training."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import time

from audit_pivot32 import INPUTS, file_hash, payload_hash, read, require, rows, write
from rl.equality_explorer.data import alpha_key
from rl.equality_explorer.qlora_oracle import input_key
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from v37_audit_native import (
    COMMIT,
    NORMALIZER,
    RELEASE,
    ROOT,
    STUDY,
    publish_rows,
    schedule,
)
from v37_next_native import seal, validate

OUT = STUDY.parent / "next-embargo"
BANK = STUDY / "retrieval/initial-bank.jsonl.gz"
DATA = INPUTS / "cohort/dataset/examples.jsonl.gz"
HELD = {"lts", "trash"}


def split(data, held):
    groups = defaultdict(list)
    test = set()
    for r in data:
        k = input_key(r)
        require(
            (r["split"], r["family"] in HELD) in {("test", True), ("train", False)},
            "Embargoed family",
        )
        if r["split"] == "test":
            test.add(k)
        else:
            groups[k].append(r)
    require(
        test == set(held) and not test.intersection(groups),
        "Train/held-out input collision",
    )
    require(
        not {x["group"] for g in groups.values() for x in g}.intersection(
            r["group"] for r in held.values()
        ),
        "Shared problem",
    )
    return groups


def scoped(r, n):
    return sha256((alpha_key(r["context"]) + "\n" + n).encode()).hexdigest()


def guard_bank(bank, groups, forbidden, held_groups):
    for r in bank:
        k = r["input_key"]
        require(
            r["split"] == "train"
            and k == input_key(r)
            and k in groups
            and r["group"] not in held_groups,
            "Unexpected retrieval source",
        )
        require(
            any(
                x["id"] == r["id"]
                and x["group"] == r["group"]
                and x["context"] == r["context"]
                and x["source"] == r["source"]
                for x in groups[k]
            ),
            "Retrieval provenance mismatch",
        )
        for field in ("normalized_source", "normalized_candidate"):
            require(
                scoped(r, r[field]) not in forbidden, "Normalized retrieval collision"
            )


def normalized(groups):
    with RewriteNormalizer(NORMALIZER, RELEASE) as norm:
        for k, g in sorted(groups.items()):
            r = g[0]
            require(
                len({(x["source"], x["context"], x["family"], x["origin"]) for x in g})
                == 1,
                "Ambiguous representative",
            )
            src = norm.normalize(r["context"], r["source"])
            targets = [
                dict(text=t, normalization=norm.normalize(r["context"], t))
                for t in sorted({x["target"] for x in g})
            ]
            require(
                not any(
                    x.get("unresolved_obligations")
                    for x in [src] + [v["normalization"] for v in targets]
                ),
                "Incomplete normalization",
            )
            yield dict(
                input_key=k,
                id=r["id"],
                members=[x["id"] for x in g],
                source=src,
                teachers=targets,
            )


def check(native=False):
    data = list(rows(DATA))
    held = schedule()
    groups = split(data, held)
    refs = read(STUDY / "menus/references.json")
    require(
        len(held) == 649
        and len(groups) == 3568
        and sum(map(len, groups.values())) == 3708,
        "Unexpected cohort",
    )
    require(
        payload_hash(DATA)
        == read(ROOT / "replication/inputs.json")["cohort/dataset/examples.jsonl"][
            "sha256"
        ],
        "Dataset pin",
    )
    bank = list(rows(BANK))
    require(
        len(bank) == 733
        and file_hash(BANK)
        == read(STUDY / "retrieval/training-bank.json")["bank_gzip_sha256"],
        "Unregistered bank",
    )
    test_norms = {
        scoped(r, n)
        for k, r in held.items()
        for n in [refs[k]["source"], *refs[k]["teachers"]]
    }
    guard_bank(bank, groups, test_norms, {r["group"] for r in held.values()})
    design = dict(
        acgn=COMMIT,
        key="sha256(alpha(declarations) + LF + v3.7 normalized_sha256). Also compare full contextual alpha keys and family names.",
        policy="Group only identical contexts and sources. Preserve every teacher exclusion. Check train and bank endpoints against all test sources and teachers before use.",
        sha256={
            str(p.relative_to(ROOT)): file_hash(p)
            for p in [
                DATA,
                BANK,
                INPUTS / "schedules/heldout.jsonl.gz",
                STUDY / "menus/references.json",
                Path(__file__),
            ]
        },
    )
    proof = OUT / "training-reference-proof.jsonl.gz"
    if native:
        OUT.mkdir(exist_ok=True)
        require(not (OUT / "SHA256SUMS").exists(), "Already sealed")
        write(OUT / "design.json", design)
        start = time.monotonic()
        publish_rows(proof, normalized(groups))
        duration = time.monotonic() - start
    else:
        validate(OUT)
        require(read(OUT / "design.json") == design, "Changed registration")
    found = set()
    sources = set()
    protected = set()
    calls = 0
    for p in rows(proof):
        k = p["input_key"]
        require(
            k not in found
            and p["members"] == [x["id"] for x in groups[k]]
            and [t["text"] for t in p["teachers"]]
            == sorted({x["target"] for x in groups[k]}),
            "Lost input or teacher",
        )
        found.add(k)
        sources.add(p["source"]["normalized_sha256"])
        for n in [p["source"]] + [t["normalization"] for t in p["teachers"]]:
            protected.add(scoped(groups[k][0], n["normalized_sha256"]))
            calls += n["sat_queries"]
    require(
        found == set(groups) and not protected.intersection(test_norms),
        "Missing input or normalized train/held-out collision",
    )
    bare = {r["source"] for r in refs.values()}
    summary = dict(
        train_rows=3708,
        train_inputs=len(found),
        heldout_inputs=len(held),
        training_families=dict(
            Counter(r["family"] for g in groups.values() for r in g)
        ),
        train_origins=dict(Counter(g[0]["origin"] for g in groups.values())),
        heldout_families=sorted(HELD),
        bank=len(bank),
        contextual_alpha_overlap=0,
        normalized_contextual_endpoint_overlap=0,
        bare_formula_overlap=len(sources & bare),
        bank_bare_source_overlap=len(bare & {r["normalized_source"] for r in bank}),
        bank_bare_candidate_overlap=len(
            bare & {r["normalized_candidate"] for r in bank}
        ),
    )
    if native:
        write(OUT / "summary.json", summary)
        write(
            OUT / "resource-curves.json",
            [
                dict(inputs=0, wall_s=0, sat_calls=0, cuda_s=0),
                dict(inputs=len(groups), wall_s=duration, sat_calls=calls, cuda_s=0),
            ],
        )
        (OUT / "README.md").write_text("""# Split gate

Run `PYTHONPATH=.:scripts python scripts/v37_embargo.py` before any retrieval or training.
Use `--native` in a clean output directory to regenerate the reference proof.
Declarations determine types and multiplicities. A bare expression such as V0 = V1 can recur under different declarations.
The summary reports these bare-hash coincidences separately. Full contextual inputs, normalized endpoints and problem families must be disjoint.
The original 733-entry evaluation bank stays frozen. No held-out output is an example.
""")
        seal(OUT)
    else:
        require(read(OUT / "summary.json") == summary, "Summary mismatch")
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    print(check(cli.parse_args().native))
