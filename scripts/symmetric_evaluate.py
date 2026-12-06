"""Evaluate a symmetric adapter on the archived 649 x 8 schedule and classify full-menu pivots."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import replicate, symmetric_meter
from rl.equality_explorer.qlora_train import write_json


def packed(path, expected_digest):
    payload = gzip.decompress(path.read_bytes())
    if sha256(payload).hexdigest() != expected_digest:
        raise ValueError(f"Archived membership payload changed: {path}")
    return [json.loads(line) for line in payload.splitlines()]


def summarize(work, arm):
    archive = ROOT / "evidence/v3.6/pivot-search-32/menus"
    menu_receipt = replicate.read(archive/"summary.json")
    menu_build = replicate.read(archive/"menus.build.json")
    schedule_path = work/"schedules/heldout.jsonl"
    if (replicate.digest(archive/"menus.build.json") != menu_receipt["menu_build_sha256"] or
        replicate.digest(schedule_path) != menu_build["schedule_sha256"] or
        replicate.digest(replicate.NORMALIZER/"build.json") != menu_build["normalizer_sha256"]):
        raise ValueError("Archived full menu, input order or normalizer changed")
    menus = packed(archive/"menus.jsonl.gz", menu_build["menu_sha256"])
    raw_extra = packed(archive/"raw-extra-options.jsonl.gz", menu_receipt["raw_extra_sha256"])
    extras = {r["input_key"]:r for r in raw_extra}
    rows = list(replicate.jsonl(schedule_path))
    if [m["input_key"] for m in menus] != [r["input_key"] for r in rows] or len(rows)!=649:
        raise ValueError("The full-menu index must cover all 649 inputs in order")
    folder = work/"scored"/arm
    actual = replicate.read(folder/"summary.json")
    hashes = {stem:replicate.digest(folder/(stem+".jsonl")) for stem in ("draws","discoveries")}
    if not actual["complete"] or any(actual[k+"_sha256"] != v for k,v in hashes.items()):
        raise ValueError("Native verifier evidence is incomplete or its payload changed")
    draws, discoveries = defaultdict(list), {}
    for d in replicate.jsonl(folder/"draws.jsonl"):
        draws[d["input_key"]].append(d)
    for d in replicate.jsonl(folder/"discoveries.jsonl"):
        pair = d["input_key"],d["normalized_candidate"]
        if pair in discoveries:
            raise ValueError("Duplicate credited normalized pair")
        discoveries[pair] = d
    by_origin, pair_rows = defaultdict(Counter), []
    for row, menu in zip(rows, menus, strict=True):
        key = row["input_key"]
        group = draws.pop(key)
        if [r["ordinal"] for r in group] != list(range(1,9)):
            raise ValueError("Expected exactly eight ordered draws per input")
        eligible = set(menu["keys"].values())
        extra = extras.get(key, {"keys":{},"unresolved":[]})
        if menu["unresolved_menu"] or extra["unresolved"]:
            raise ValueError("Incomplete normalization for a source mutation menu")
        all_keys = eligible | set(extra["keys"].values())
        ctr = by_origin[row["origin"]]
        typed = sum(r["verification"]["typed"] for r in group)
        ctr.update(inputs=1,draws=len(group),typed=typed,typed_repeats=sum(r["typed_repeat"] for r in group))
        flags = Counter()
        for d in group:
            if not d["discovery"]:
                continue
            target = d["normalized_candidate"]
            proof = discoveries.pop((key,target))
            if d["ordinal"] != proof["first_draw"] or d["candidate"] != proof["candidate"]:
                raise ValueError("Discovery and per-draw evidence disagree")
            flags.update(verified=1, outside_eligible=target not in eligible, outside_raw=target not in all_keys)
            pair_rows.append(dict(input_key=key,origin=row["origin"],id=row["id"],first_draw=d["ordinal"],
                                  normalized_candidate=target,candidate=d["candidate"],
                                  outside_eligible=target not in eligible,outside_raw=target not in all_keys))
        for field in ("verified","outside_eligible","outside_raw"):
            ctr[field+"_pairs"] += flags[field]
            ctr[field+"_inputs"] += bool(flags[field])
    if draws or discoveries:
        raise ValueError("Unmatched solver evidence outside the held-out input schedule")
    totals = sum(by_origin.values(), Counter())
    if (totals["verified_pairs"]!=actual["discoveries"] or totals["typed"]!=actual["typed"] or
            totals["typed_repeats"]!=actual["typed_repeats"]):
        raise ValueError("Origin split and native totals disagree")
    def stats(counts):
        return {**counts, "typed_rate":counts["typed"]/counts["draws"],
                "typed_repeat_rate":counts["typed_repeats"]/counts["typed"] if counts["typed"] else None}
    return dict(arm=arm, budgets="649 held-out inputs x 8 draws", by_origin={k:stats(v) for k,v in by_origin.items()},
                total=stats(totals), hashes=hashes, normalized_menu_sha256=menu_build["menu_sha256"],
                raw_extra_sha256=menu_receipt["raw_extra_sha256"], pairs=pair_rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["generate", "score", "confirm", "summarize"])
    cli.add_argument("--work",required=True,type=Path,help="Fresh or previously prepared evaluation directory")
    cli.add_argument("--base", type=Path)
    cli.add_argument("--artifact", type=Path, help="Clean, built copy of the frozen auditor checkout for confirm")
    cli.add_argument("--trained",type=Path,help="Completed symmetric training directory containing adapter/")
    args=cli.parse_args()
    work=args.work.resolve()
    if args.stage=="confirm":
        if not args.artifact:
            cli.error("--artifact is required for fresh-JVM confirmation")
        auditor = ROOT / "evidence/v3.6/matched-706"
        pinned = (auditor/"provenance/artifact-commit.txt").read_text()
        destination = work/"evidence/artifact-commit.txt"
        destination.parent.mkdir(exist_ok=True, parents=True)
        if destination.exists() and destination.read_text()!=pinned:
            raise ValueError("Conflicting auditor checkout receipt")
        destination.write_text(pinned)
        subprocess.run([sys.executable,str(auditor/"auditors/native_confirm.py"),"--artifact",str(args.artifact),
                        "--work",str(work),"--arm","direct"], check=True)
        return
    if args.stage=="summarize":
        write_json(work/"pivot-summary.json", summarize(work,"direct"))
        return
    if not args.trained or (args.stage=="generate" and not args.base):
        cli.error("--trained is required for both stages and --base for generation")
    train_dir=args.trained.resolve()
    receipt=replicate.read(train_dir/"report.json")
    if (not receipt["complete"] or receipt["algorithm"]!="RLOO" or receipt["groups"]!=706 or
            replicate.digest(train_dir/"adapter/adapter_model.safetensors")!=receipt["adapter_sha256"]):
        raise ValueError("Expected a completed 706-group symmetric RLVR checkpoint")
    replicate.prepare(work)
    pointer=work/"training/direct"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    if not pointer.exists():
        pointer.symlink_to(train_dir,target_is_directory=True)
    if pointer.resolve()!=train_dir:
        raise ValueError("This evaluation directory was prepared for another checkpoint")
    if args.stage=="generate":
        symmetric_meter.generate(work,args.base)
    else:
        symmetric_meter.score(work)
        write_json(work/"resource-curves.json", symmetric_meter.curves(work))
        write_json(work/"pivot-summary.json", summarize(work,"direct"))


if __name__=="__main__":
    main()
