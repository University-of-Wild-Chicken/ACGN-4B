#!/usr/bin/env python3
"""Bind both schedules to frozen inputs, independently rebuild all exclusions, and check pinned source."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from audit_matched import (
    inputs,
    sha,
    read,
    rows,
    eq,
    ensure,
    digest,
    teacher_surfaces,
    FROZEN,
    seed,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    work = a.work.resolve()
    repo = a.repo.resolve()
    sys.path.insert(0, str(repo))
    recipe = inputs(work, repo)
    from rl.equality_explorer.data import alpha_key
    from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer

    protocol = read(work / "evidence/protocol.json")

    def rev(p):
        return subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
        ).strip()

    eq(rev(repo), protocol["artifact_commit"], "artifact commit")
    eq(rev(repo / ".deps/acgn-v3.6"), FROZEN, "dependency commit")
    for path in (repo, repo / ".deps/acgn-v3.6"):
        eq(
            subprocess.check_output(
                ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"], text=True
            ),
            "",
            "tracked source edits",
        )
    for name, digest_value in protocol["sha256"].items():
        path = (
            repo / name
            if name.split("/")[0] in ("build", "rl", "scripts", "replication")
            else work / name
        )
        eq(sha(path), digest_value, "protocol " + name)
    schedule = {name: rows(work / "schedules" / f"{name}.jsonl") for name in ("train", "heldout")}
    dataset = rows(work / "cohort/dataset/examples.jsonl")
    d = {r["id"]: r for r in dataset}
    assert len(d) == len(dataset)
    keys = {name: {r["input_key"] for r in ordered} for name, ordered in schedule.items()}
    assert not keys["train"] & keys["heldout"]
    blind = {r["input_key"]: r for r in rows(work / "cohort/blind/selected-inputs.jsonl")}
    refs = {r["input_key"]: r for r in rows(work / "cohort/blind/selected-reward-exclusions.jsonl")}
    eq(set(blind), keys["train"], "selected order coverage")
    eq(set(refs), keys["train"], "exclusion coverage")
    result = {}
    with RewriteNormalizer(repo / "build/normalizer", repo / ".deps/acgn-v3.6") as norm:
        for name, ordered in schedule.items():
            split = "train" if name == "train" else "test"
            eq(len(keys[name]), len(ordered), "duplicate input")
            eq(
                len(ordered),
                recipe["rlvr_steps" if name == "train" else "heldout_inputs"],
                "requested cohort",
            )
            teachers = teacher_surfaces(work, ordered, split)
            all_keys = []
            for i, r in enumerate(ordered, 1):
                k = r["input_key"]
                eq(k, digest(alpha_key(r["context"] + " " + r["source"])), "alpha key")
                ref = d[r["id"]]
                eq(ref["split"], split, "dataset split")
                for key in ("source", "context", "origin", "group"):
                    eq(ref[key], r[key], "dataset source " + key)
                src = norm.normalize(r["context"], r["source"])
                ensure(not src.get("unresolved_obligations"), "unresolved source")
                ns = [norm.normalize(r["context"], t) for t in sorted(teachers[k])]
                ensure(
                    ns and all(not x.get("unresolved_obligations") for x in ns),
                    "unresolved teacher",
                )
                teacher_keys = sorted({x["normalized_sha256"] for x in ns})
                all_keys.append((k, src["normalized_sha256"], teacher_keys))
                if name == "train":
                    eq(r["sampling_seed"], seed("qlora-rlvr", i, r["id"]), "train seed")
                    eq({field: r[field] for field in blind[k]}, blind[k], "sealed blind source")
                    eq(
                        (src["ast_sha256"], src["normalized_sha256"], teacher_keys),
                        (
                            refs[k]["source_ast_sha256"],
                            refs[k]["normalized_source_sha256"],
                            refs[k]["normalized_teacher_sha256"],
                        ),
                        "frozen training reference",
                    )
                else:
                    eq(r["sampling_seed"], seed("qlora-heldout", r["id"]), "held-out seed")
            result[name] = dict(
                inputs=len(ordered),
                distinct_teacher_pairs=sum(len(t) for _, _, t in all_keys),
                ordered_source_teacher_sha256=digest(json.dumps(all_keys, separators=(",", ":"))),
            )
    result.update(
        acgn=FROZEN,
        artifact=protocol["artifact_commit"],
        protocol_sha256=sha(work / "evidence/protocol.json"),
        auditor_sha256=sha(Path(__file__)),
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
