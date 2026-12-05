#!/usr/bin/env python3
"""Classify the matched-706 direct discoveries against every one-step mutation of their inputs."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from replicate import CLASSES, NORMALIZER, RELEASE, ROOT, digest, jsonl, read
from rl.equality_explorer.exclusion_mutation import write_json
from rl.equality_explorer.mutation_membership import normalize_menu
from rl.equality_explorer.prepare_mutation_menus import prepare
from rl.equality_explorer.proposals import proposal_candidates
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.verifier import Verifier

MATCHED = ROOT / "evidence/v3.6/matched-706"
EXPLORER = ROOT / "rl/equality_explorer"
RUNTIME = EXPLORER / "normalizer_runtime.py"


def packed_rows(path, expected):
    raw = gzip.decompress(path.read_bytes())
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")
    return [json.loads(line) for line in raw.splitlines()]


def discoveries(arm):
    receipt = read(MATCHED / "native-confirm" / arm / "receipt.json")
    data = packed_rows(MATCHED / "scored" / arm / "discoveries.jsonl.gz", receipt["discovery_ledger_sha256"])
    if not receipt["complete"] or len(data) != receipt["confirmed_distinct"]:
        raise ValueError(f"Incomplete native replay for {arm}")
    return data


def membership(key, keys, unresolved):
    witnesses = [text for text, target in keys.items() if target == key and text not in unresolved]
    status = "inside" if witnesses else ("unresolved" if unresolved else "outside")
    return status, witnesses


def write_rows(path, records):
    tmp = path.with_suffix(".partial")
    with tmp.open("w") as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(path)


def write_catalog(path, records):
    lines = ["# Direct-RLVR-only rewrites in the eight-draw comparison", "",
             "Each entry gives the original predicate, the model rewrite and membership in its full eligible "
             "one-step mutation menu. Inside entries include the exact menu spelling with the same normalized key. "
             "Draw numbers refer to the eight direct model attempts for that input. The machine-readable "
             "membership file also includes the discoveries shared with the eight-draw uniform arm.", ""]
    for row in records:
        if row["uniform8_shared"]:
            continue
        lines.extend([f"## {row['id']} · draw {row['first_draw']} · {row['membership']}", "",
                      f"Group `{row['group']}` · {row['origin']}", "",
                      f"**Declarations**\n\n`{row['context']}`", "",
                      f"**Input**\n\n`{row['source']}`", "", f"**Rewrite**\n\n`{row['candidate']}`", ""])
        for text in row["menu_witnesses"]:
            lines.extend([f"**Menu witness**\n\n`{text}`", ""])
        if row["membership"] != row["raw_membership"]:
            lines.extend([f"Before token and position eligibility filters: {row['raw_membership']}.", ""])
    path.write_text("\n".join(lines))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", required=True, type=Path, help="directory for the menu index and classification")
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    menu = out / "menus.jsonl"
    protocol = read(MATCHED / "provenance/protocol.json")
    if (read(ROOT / "deps/acgn.json") != protocol["acgn"]
            or digest(NORMALIZER / "build.json") != protocol["sha256"]["build/normalizer/build.json"]
            or digest(CLASSES.parent / "build.json") != protocol["sha256"]["build/verifier/build.json"]):
        raise ValueError("Use the verifier and normalizer pinned by the matched run")
    schedule_hash = protocol["sha256"]["schedules/heldout.jsonl"]
    packed = ROOT / "replication/inputs/schedules/heldout.jsonl.gz"
    schedule = packed_rows(packed, schedule_hash)
    if not menu.exists():
        with TemporaryDirectory() as scratch:
            schedule_file = Path(scratch) / "heldout.jsonl"
            schedule_file.write_bytes(gzip.decompress(packed.read_bytes()))
            prepare(schedule_file, menu, normalizer=NORMALIZER, classes=CLASSES,
                    release=RELEASE, normalizer_runtime=RUNTIME)
    build = read(menu.with_suffix(".build.json"))
    manifest = {"complete": True, "menu_sha256": digest(menu), "schedule_sha256": schedule_hash,
                "normalizer_sha256": digest(NORMALIZER / "build.json"), "normalizer_runtime_sha256": digest(RUNTIME),
                "strict_class_sha256": digest(CLASSES / "explorer/EqualityVerifier.class"),
                "builder_sha256": digest(EXPLORER / "prepare_mutation_menus.py")}
    if any(build[k] != v for k, v in manifest.items()):
        raise ValueError("Original-menu receipt differs from the matched run inputs or current builder")
    direct, uniform = discoveries("direct"), discoveries("uniform")
    by_input = defaultdict(list)
    for row in direct:
        by_input[row["input_key"]].append(row)
    shared = {(r["input_key"], r["normalized_candidate"]) for r in uniform}
    membership_rows, raw_extras = [], []
    counts = Counter()
    with RewriteNormalizer(NORMALIZER, RELEASE) as norm, Verifier(CLASSES, RELEASE) as verifier:
        for scheduled, original in zip(schedule, jsonl(menu), strict=True):
            k, context, src = scheduled["input_key"], scheduled["context"], scheduled["source"]
            if (original["input_key"], original["id"]) != (k, scheduled["id"]):
                raise ValueError("Menu and schedule order differ")
            eligible = original["keys"]
            if set(original["uniform32"]) != set(eligible) or len(original["uniform32"]) != len(eligible):
                raise ValueError("Incomplete eligible menu")
            raw = proposal_candidates(src, limit=sys.maxsize)
            if not set(eligible).issubset(raw) or len(raw) != len(set(raw)):
                raise ValueError("Raw menu omitted eligible surfaces or repeated a surface")
            extras = [text for text in raw if text not in eligible]
            extra_keys, extra_unresolved = normalize_menu(
                extras, context, norm.normalize, lambda candidate: verifier.score(context, src, candidate))
            unresolved = original["unresolved_menu"]
            counts.update(inputs=1, empty_eligible_menus=not eligible, eligible_options=len(eligible),
                          eligible_unresolved=len(unresolved), raw_options=len(raw), raw_extra_options=len(extras),
                          raw_extra_unresolved=len(extra_unresolved), raw_extra_inputs=bool(extras),
                          raw_extra_untyped=sum(key is None for key in extra_keys.values()))
            if extras:
                raw_extras.append(dict(id=scheduled["id"], input_key=k, keys=extra_keys, unresolved=extra_unresolved))
            for d in by_input[k]:
                if (d["id"], d["context"], d["source"]) != (scheduled["id"], context, src):
                    raise ValueError("Discovery and menu belong to different inputs")
                key = d["normalized_candidate"]
                checked = norm.normalize(context, d["candidate"])
                if checked["normalized_sha256"] != key or checked.get("unresolved_obligations"):
                    raise ValueError("Fresh normalization disagrees with the discovery key")
                status, witnesses = membership(key, eligible, unresolved)
                raw_status, raw_witnesses = membership(key, eligible | extra_keys, unresolved + extra_unresolved)
                membership_rows.append(dict(
                    id=d["id"], input_key=k, group=d["group"], origin=d["origin"], context=context, source=src,
                    candidate=d["candidate"], normalized_candidate=key, first_draw=d["first_draw"],
                    uniform8_shared=(k, key) in shared, membership=status, menu_witnesses=witnesses,
                    eligible_menu_size=len(eligible), raw_membership=raw_status, raw_menu_size=len(raw),
                    raw_menu_witnesses=raw_witnesses))
    if len({(r["input_key"], r["normalized_candidate"]) for r in membership_rows}) != len(direct):
        raise ValueError("Duplicate or missing direct discovery")
    direct_only = [r for r in membership_rows if not r["uniform8_shared"]]
    outside = [r for r in direct_only if r["membership"] == "outside"]
    write_rows(out / "membership.jsonl", membership_rows)
    write_rows(out / "raw-extra-options.jsonl", raw_extras)
    write_catalog(out / "direct-only.md", membership_rows)
    summary = dict(acgn=protocol["acgn"]["commit"], seed=protocol["seed"], menu_counts=dict(counts),
                   direct=len(direct), direct_only=len(direct_only), shared=len(direct)-len(direct_only),
                   direct_only_membership=dict(Counter(r["membership"] for r in direct_only)),
                   direct_only_outside_inputs=len({r["input_key"] for r in outside}),
                   all_direct_membership=dict(Counter(r["membership"] for r in membership_rows)),
                   raw_direct_only_membership=dict(Counter(r["raw_membership"] for r in direct_only)),
                   raw_changed_classifications=sum(r["raw_membership"] != r["membership"] for r in membership_rows),
                   menu_build_sha256=digest(menu.with_suffix(".build.json")),
                   membership_sha256=digest(out / "membership.jsonl"), raw_extra_sha256=digest(out / "raw-extra-options.jsonl"))
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
