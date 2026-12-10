#!/usr/bin/env python3
"""Rebuild normalized menus and run the complete two-stage CPU screen on ACGN v3.7."""
import argparse
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import tempfile
import time

from replicate import ROOT, SEED, digest, prepare
from audit_pivot32 import indexed, payload_hash, read, require, rows
from escape_baseline import load_draws
from escape_families.cohort import emit_gzip
from escape_full_root import TEST, cpu_decisions, publish_json, totals
from frontier_meter import FIELDS
from full_menu_screen import continue_screen
from residual_search import BUDGET, GPU_DRAWS, Screen, WARM_FIELDS, allocate
from rl.equality_explorer.exclusion_mutation import mutation_menu
from rl.equality_explorer.mutation_membership import normalize_menu
from rl.equality_explorer.proposals import proposal_candidates
from rl.equality_explorer.qlora_oracle import input_key
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

RELEASE = ROOT / ".deps/acgn-v3.7"
BUILD = ROOT / "build/v3.7"
CLASSES = BUILD / "verifier/classes"
NORMALIZER = BUILD / "normalizer"
SEMANTIC = BUILD / "semantic/classes"
COMMIT = "f80b6012ba8082c8ec1c8f826276e78a35e8d434"
STUDY = ROOT / "evidence/v3.7/full-menu-multiseed"
SCHEDULE = ROOT / "replication/inputs/schedules/heldout.jsonl"
DATA = ROOT / "replication/inputs/cohort/dataset/examples.jsonl"


def release_module(name):
    """Isolate a copy of the registered engine with the new native dependency bindings."""
    spec = spec_from_file_location(f"acgn_v37_{name}", Path(__file__).with_name(name + ".py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.RELEASE, mod.CLASSES = RELEASE, CLASSES
    mod.NORMALIZER, mod.SEMANTIC = NORMALIZER, SEMANTIC
    return mod


def frontier_type(seed=SEED):
    mod = release_module("frontier_search")
    mod.SEED = seed
    return mod.Frontier


def seal(directory, names):
    (directory / "SHA256SUMS").write_text("".join(f"{digest(directory / n)}  {n}\n" for n in sorted(names)))


def check_seal(directory):
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        require(digest(directory / name) == checksum, f"Changed CPU artifact {name}")


def schedule():
    manifest = read(ROOT / "replication/inputs.json")
    for rel, path in (("schedules/heldout.jsonl", SCHEDULE), ("cohort/dataset/examples.jsonl", DATA)):
        require(payload_hash(path) == manifest[rel]["sha256"], f"Changed cohort member {rel}")
    data = list(rows(SCHEDULE))
    require(len(data) == len(indexed(data, "input_key")) == 649, "Incomplete or duplicated held-out cohort")
    return data


def prepare_menus(root, records):
    out = root / "menus"
    out.mkdir(parents=True)
    started = time.monotonic()
    teachers = defaultdict(set)
    for r in rows(DATA):
        if r["split"] == "test":
            teachers[input_key(r)].add(r["target"])
    refs, checked, menus = {}, [], []
    with RewriteNormalizer(NORMALIZER, RELEASE) as norm, Verifier(CLASSES, RELEASE, 60) as verifier:
        for r in records:
            k = r["input_key"]
            src = norm.normalize(r["context"], r["source"])
            known = [(text, norm.normalize(r["context"], text)) for text in sorted(teachers[k])]
            require(known and not src.get("unresolved_obligations") and not any(
                n.get("unresolved_obligations") for _, n in known), "Unresolved source or teacher")
            refs[k] = dict(source=src["normalized_sha256"], source_ast=src["ast_sha256"],
                           teachers=sorted({n["normalized_sha256"] for _, n in known}))
            checked.append(dict(input_key=k, source=src, teachers=[dict(text=t, normalization=n) for t, n in known]))
            raw = proposal_candidates(r["source"], limit=sys.maxsize)
            filtered = mutation_menu(r["context"], r["source"])
            require(len(raw) == len(set(raw)) and set(filtered) <= set(raw), "Inconsistent root generator")
            keys, unresolved = normalize_menu(raw, r["context"], norm.normalize,
                                             lambda text: checked_native(verifier, r, text, SEMANTIC))
            menus.append(dict(input_key=k, id=r["id"], uniform32=filtered, raw=raw, keys=keys,
                              unresolved_menu=[s for s in filtered if s in unresolved], raw_unresolved=unresolved))
    emit_gzip(out / "menus.jsonl.gz", menus)
    emit_gzip(out / "reference-proof.jsonl.gz", checked)
    publish_json(out / "references.json", refs)
    publish_json(out / "summary.json", dict(acgn_commit=COMMIT, schedule_sha256=payload_hash(SCHEDULE),
        dataset_sha256=payload_hash(DATA), inputs=len(records), menu_sha256=payload_hash(out / "menus.jsonl.gz"),
        menu_archive_sha256=digest(out / "menus.jsonl.gz"), references_sha256=digest(out / "references.json"),
        reference_proof_sha256=digest(out / "reference-proof.jsonl.gz"), normalizer_sha256=digest(NORMALIZER / "build.json"),
        verifier_sha256=digest(CLASSES.parent / "build.json"), raw_spellings=sum(len(m["raw"]) for m in menus),
        capped_spellings=sum(len(m["uniform32"]) for m in menus), elapsed_s=time.monotonic() - started))
    seal(out, ("menus.jsonl.gz", "reference-proof.jsonl.gz", "references.json", "summary.json"))


def capped(root, work):
    """Adapt input paths to the registered symbolic runner without changing its draw or timing logic."""
    out = root / "menus"
    check_seal(out)
    receipts = read(out / "summary.json")
    engine = release_module("frontier_search")
    with tempfile.TemporaryDirectory() as temp:
        view = Path(temp)
        (view / "search").mkdir()
        (view / "menus").mkdir()
        (view / "search/references.json").symlink_to((out / "references.json").resolve())
        (view / "menus/menus.jsonl.gz").symlink_to((out / "menus.jsonl.gz").resolve())
        publish_json(view / "search/protocol.json", dict(acgn_commit=COMMIT,
            schedule_sha256=receipts["schedule_sha256"], menu_sha256=receipts["menu_sha256"],
            normalizer_build_sha256=receipts["normalizer_sha256"], verifier_build_sha256=receipts["verifier_sha256"]))
        publish_json(view / "search/comparison.json", dict(references_sha256=receipts["references_sha256"]))
        engine.BASE = view
        engine.run(work / "inputs", root / "cpu-screen", "symbolic-multi")
    seal(root / "cpu-screen", ("summary.json", "protocol.json", "draws.jsonl.gz"))


def first_stage(root):
    check_seal(root / "menus")
    check_seal(root / "cpu-screen")
    records = schedule()
    refs = read(root / "menus/references.json")
    menus = indexed(rows(root / "menus/menus.jsonl.gz"), "input_key")
    protocol = read(root / "cpu-screen/protocol.json")
    manifest = read(root / "menus/summary.json")
    summary, stream = load_draws(root / "cpu-screen")
    require(protocol["arm"] == "symbolic-multi" and protocol["budget"] == BUDGET and
            protocol["seed"] == SEED and protocol["acgn"] == manifest["acgn_commit"] == COMMIT and
            protocol["cohort"] == summary["inputs"] == len(records) and summary["budget"] == BUDGET and
            not protocol["model_slots"] and summary["gpu_s"] == 0 and
            protocol["schedule_sha256"] == manifest["schedule_sha256"] == payload_hash(SCHEDULE) and
            protocol["menu_sha256"] == manifest["menu_sha256"] == payload_hash(root / "menus/menus.jsonl.gz") and
            protocol["references_sha256"] == manifest["references_sha256"] == digest(root / "menus/references.json") and
            all(protocol[k] == manifest[k] for k in ("normalizer_sha256", "verifier_sha256")),
            "CPU screen, release, references or menus differ")
    keyed = indexed(records, "input_key")
    require(set(keyed) == set(menus) == set(refs), "Incomplete root corpus")
    ds = list(stream)
    prefix, hits = defaultdict(list), set()
    for d in ds:
        k = d["input_key"]
        require(d["id"] == keyed[k]["id"] == menus[k]["id"] and d["ordinal"] == len(prefix[k]) + 1,
                "Draw is misaligned with the held-out schedule")
        if d["discovery"]:
            hits.add(k)
        prefix[k].append({f: d.get(f) for f in WARM_FIELDS})
    require(set(prefix) == set(keyed) and all(len(x) == BUDGET for x in prefix.values()) and
            len(hits) == summary["hit_at"][str(BUDGET)]["inputs_hit"], "Incomplete CPU event stream")
    residual = [r for r in records if r["input_key"] not in hits]
    keys = [r["input_key"] for r in residual]
    return ds, Screen(protocol, summary, residual, {k: prefix[k] for k in keys}, allocate(keys, GPU_DRAWS), menus, refs)


def inventory(screen):
    results = []
    for r in sorted(screen.residual, key=lambda d: d["input_key"]):
        k = r["input_key"]
        menu = screen.menus[k]
        ref = screen.references[k]
        checked = {d["candidate"]: d["normalized_candidate"] for d in screen.prefix[k] if d["candidate"] is not None}
        require(all(text in menu["keys"] and menu["keys"][text] == n for text, n in checked.items()),
                "Zero-hit root draws disagree with the new full root menu")
        evaluated = set(checked.values())
        offered = set(menu["uniform32"])
        options = []
        for text in menu["raw"]:
            n = menu["keys"][text]
            if n is None:
                group = "untyped"
            elif n == ref["source"]:
                group = "input_key"
            elif n in ref["teachers"]:
                group = "teacher_key"
            elif text in checked:
                group = "already_evaluated_spelling"
            elif n in evaluated:
                group = TEST[1]
            else:
                group = TEST[0]
            options.append(dict(candidate=text, normalized_candidate=n, in_uniform32=text in offered,
                                key_evaluated=n is not None and n in evaluated, spelling_evaluated=text in checked,
                                selection=group))
        results.append(dict(input_key=k, id=r["id"], origin=r["origin"], options=options))
    return results


def full_root(root):
    ds, screen = first_stage(root)
    inv = inventory(screen)
    out = root / "full-root"
    out.mkdir()
    started = time.monotonic()
    emit_gzip(out / "inventory.jsonl.gz", inv)
    engine = release_module("escape_full_root")
    engine.score(out, inv, indexed(screen.residual, "input_key"), screen.references)
    cost = read(out / "cost.json")
    cost.update(through_native_ledger_wall_s=time.monotonic() - started)
    publish_json(out / "cost.json", cost)
    data = list(rows(out / "native.jsonl.gz"))
    positives, report = totals(inv, data, screen.references)
    require(all(sum(d["cost"][k] for d in data) == cost[k] for k in FIELDS), "Inconsistent supplemental SAT ledger")
    report.update(acgn_commit=COMMIT, cpu_draws_sha256=screen.summary["draws_sha256"],
                  cpu_protocol_sha256=screen.summary["protocol_sha256"], cpu_decisions_sha256=cpu_decisions(ds),
                  script_sha256=digest(Path(__file__)), cost=cost, **{k: screen.protocol[k] for k in
                  ("menu_sha256", "schedule_sha256", "references_sha256", "normalizer_sha256", "verifier_sha256")})
    emit_gzip(out / "verified.jsonl.gz", positives)
    publish_json(out / "summary.json", report)
    seal(out, ("cost.json", "inventory.jsonl.gz", "native.jsonl.gz", "verified.jsonl.gz", "summary.json"))


def combined(root):
    ds, screen = first_stage(root)
    require(list(rows(root / "full-root/inventory.jsonl.gz")) == inventory(screen), "Incomplete supplemental menu")
    ready = continue_screen(screen, root / "full-root")
    refs_by_key = indexed(schedule(), "input_key")
    cpu_pairs = [(d["input_key"], d["normalized_candidate"]) for d in ds if d["discovery"]]
    extra_pairs = [(d["input_key"], d["normalized_candidate"]) for d in rows(root / "full-root/verified.jsonl.gz")]
    require(len(set(cpu_pairs + extra_pairs)) == len(cpu_pairs + extra_pairs), "A CPU pair was credited twice")
    keys = [r["input_key"] for r in ready.residual]
    ids = [dict(input_key=k, id=refs_by_key[k]["id"], origin=refs_by_key[k]["origin"], draws=ready.budgets[k]) for k in keys]
    origins = Counter(refs_by_key[k]["origin"] for k in keys)

    def counts(pairs):
        return {label: dict(rewrites=len(group), hit_inputs=len({k for k, _ in group})) for label in
                ("all", "alloy4fun", "synthetic") if (group := [p for p in pairs if label == "all" or
                refs_by_key[p[0]]["origin"] == label]) or label in ("all", "alloy4fun", "synthetic")}

    report = dict(acgn_commit=COMMIT, inputs=len(refs_by_key), residual=len(keys), human_inputs=origins["alloy4fun"],
                  generated_inputs=origins["synthetic"], capped=counts(cpu_pairs), supplemental=counts(extra_pairs),
                  combined=counts(cpu_pairs+extra_pairs), cpu_sat_calls=screen.summary["sat_calls"]+ready.full_root["cost"]["sat_calls"],
                  cpu_wall_s=screen.summary["inclusive_elapsed_wall_s"]+ready.full_root["cost"]["wall_s"],
                  budget=GPU_DRAWS, allocation_seed=SEED, allocation=ids,
                  capped_possible=sum(d["possible_discovery"] for d in ds), cpu_draws_sha256=screen.summary["draws_sha256"],
                  cpu_protocol_sha256=screen.summary["protocol_sha256"], menus_manifest_sha256=digest(root/"menus/SHA256SUMS"),
                  full_root_manifest_sha256=digest(root/"full-root/SHA256SUMS"), full_root=ready.full_root)
    return ready, report


def load_handoff(root=STUDY):
    ready, report = combined(Path(root))
    require(report == read(Path(root) / "handoff.json"), "Sealed CPU handoff changed")
    return ready


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=STUDY)
    cli.add_argument("--work", type=Path, default=BUILD / "full-menu-multiseed")
    cli.add_argument("--stage", choices=("menus","capped","full-root","seal","audit","all"), default="audit")
    args = cli.parse_args()
    root = args.root.resolve()
    if args.stage == "audit":
        screen = load_handoff(root)
        print(f"Verified CPU handoff with {len(screen.residual)} inputs")
        return
    verify_build(CLASSES, NORMALIZER, RELEASE)
    if args.stage in ("all", "menus"):
        prepare_menus(root, schedule())
    if args.stage in ("all", "capped"):
        capped(root, args.work)
    if args.stage in ("all", "full-root"):
        full_root(root)
    if args.stage in ("all", "seal"):
        _, report = combined(root)
        publish_json(root / "handoff.json", report)
        print({k:v for k,v in report.items() if k in ("residual", "human_inputs", "generated_inputs", "combined", "cpu_sat_calls")})


if __name__ == "__main__":
    main()
