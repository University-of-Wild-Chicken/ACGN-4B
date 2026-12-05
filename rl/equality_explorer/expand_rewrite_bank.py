"""Promote verified training discoveries and explore one more edit from out-of-menu training rewrites."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .mutation_membership import normalize_menu
from . import transfer_check
from .discovery_audit import native_status
from .hybrid_mutation import keyed_menu
from .exclusion_mutation import mutation_menu
from .open_novelty import INFRA, classify
from .qlora_oracle import verify_build
from .rewrite_normalizer import RewriteNormalizer
from .rewrite_retrieval import IDENTITY, contextual_key, make_entry, read_rows, write_bank
from .score_exclusion import checked_native, digest, write
from .train import stable_seed
from .verifier import Verifier


def inventories(data):
    train, teachers, held_keys, held_groups = {}, defaultdict(set), set(), set()
    for row in read_rows(data):
        key = contextual_key(row)
        if row["split"] == "train":
            train.setdefault(key, {**{k: row[k] for k in IDENTITY if k != "input_key"}, "input_key":key})
            teachers[key].add(row["target"])
        else:
            held_keys.add(key)
            held_groups.add(row["group"])
    return train, teachers, held_keys, held_groups


def expand(args):
    out = args.output
    if out.resolve() == args.initial.resolve() or out.exists():
        raise ValueError("Choose a new bank version for output")
    initial = list(read_rows(args.initial))
    train, teachers, excluded, held_groups = inventories(args.data)
    for row in read_rows(args.embargo):
        if set(row["reasons"]) - {"pilot_train"}:
            excluded.add(row["input_key"])
    if any(x["input_key"] in excluded or x["group"] in held_groups for x in initial):
        raise ValueError("Initial bank contains a permanently embargoed source")
    out.parent.mkdir(parents=True, exist_ok=True)
    binding = dict(initial_sha256=digest(args.initial), pilot_sha256=digest(args.pilot_draws),
                   embargo_sha256=digest(args.embargo), data_sha256=digest(args.data), seed=args.seed,
                   max_old_pivots=args.old_pivots, draws_per_pivot=args.draws_per_pivot)
    pilot_summary = json.loads(args.pilot_report.read_bytes())
    if (not pilot_summary["complete"] or pilot_summary.get("stage") != "hybrid_rlvr"
            or pilot_summary.get("draws_sha256") != binding["pilot_sha256"]):
        raise ValueError("Incomplete or changed pilot training ledger")
    if args.expected_pilot_sha256 and args.expected_pilot_sha256 != binding["pilot_sha256"]:
        raise ValueError("Pilot ledger differs from the caller's pinned digest")
    binding["pilot_report_sha256"] = digest(args.pilot_report)
    verify_build(args.classes, args.normalizer, args.release)
    bank = {(r["input_key"], r["normalized_candidate"]):r for r in initial}
    if len(bank) != len(initial):
        raise ValueError("Duplicate normalized pair in initial bank")
    found = defaultdict(set)
    for k, dst in bank:
        found[k].add(dst)
    candidates = sorted((k,d) for (k,d),r in bank.items() if r["outside_mutation_menu"])
    old_pivots = random.Random(args.seed).sample(candidates, min(len(candidates),args.old_pivots))
    new_pivots = []
    counts = Counter()
    with ExitStack() as stack:
        directory = Path(stack.enter_context(TemporaryDirectory(dir=out.parent)))
        normalizer_type = RewriteNormalizer
        if args.normalizer_runtime:
            spec = importlib.util.spec_from_file_location("bank_growth_normalizer", args.normalizer_runtime)
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            normalizer_type = runtime.bind()
        norm = stack.enter_context(normalizer_type(args.normalizer, args.release))
        verifier = stack.enter_context(Verifier(args.classes, args.release, timeout=60))
        larger = transfer_check.Worker(transfer_check.build(directory, args.release), timeout=60)
        stack.callback(larger.close)
        references = {}
        decisions = stack.enter_context((directory / "decisions.jsonl").open("w"))

        def consider(key, text, lineage, *, expected=None):
            row = train[key]
            if key in excluded or row["group"] in held_groups:
                return "embargoed", None
            if key not in references:
                src = norm.normalize(row["context"],row["source"])
                known = [norm.normalize(row["context"],t) for t in teachers[key]]
                if src.get("unresolved_obligations") or not known or any(t.get("unresolved_obligations") for t in known):
                    raise ValueError("Unresolved training references")
                ctx, source = row["context"], row["source"]
                mapping, unresolved = normalize_menu(mutation_menu(ctx, source), ctx, norm.normalize,
                                                      lambda option: verifier.score(ctx, source, option))
                references[key] = src, {x["normalized_sha256"] for x in known}, set(mapping.values()), unresolved
            src, teacher_keys, menu, unresolved = references[key]
            v = checked_native(verifier,row,text,args.semantic_classes)
            if v["status"] in INFRA:
                raise RuntimeError(f"Training bank verifier failed: {v['status']}")
            if (v.get("canonical_status")=="CANONICAL_ERROR" or not classify(v,0.)["novelty_eligible"]
                    or v.get("canonical_equal") is not False or v["command_rules"]):
                return "scope3_or_candis", None
            dst = norm.normalize(row["context"],text)
            target = dst["normalized_sha256"]
            if expected is not None and expected != target:
                raise ValueError("Pilot normalized key differs on re-verification")
            if dst.get("unresolved_obligations") or target in teacher_keys or target==src["normalized_sha256"]:
                return "input_teacher_or_unresolved", None
            if target in found[key]:
                return "known", None
            checks = larger.check({**row,"candidate":text})["checks"]
            if any(x["status"] in ("ERROR","TIMEOUT") for x in checks):
                checks = larger.check({**row,"candidate":text})["checks"]
            if any(x["status"] in ("ERROR","TIMEOUT") for x in checks):
                raise RuntimeError("Bank growth transfer check unavailable")
            if not native_status(checks):
                return "larger_scope_rejected", None
            entry = make_entry(row,text,source_norm=src,candidate_norm=dst,teacher_keys=teacher_keys,verification=v,
                               checks=checks,menu_keys=menu,unresolved_menu=unresolved,provenance=[lineage])
            bank[key,target] = entry
            found[key].add(target)
            return "added", entry

        for d in read_rows(args.pilot_draws):
            if not d["discovery"]:
                continue
            k = d["input_key"]
            if k not in train or d["id"] != train[k]["id"]:
                raise ValueError("Pilot row absent from registered training sources")
            lineage = dict(kind="pilot_rlvr",ledger_sha256=binding["pilot_sha256"],ordinal=d["ordinal"])
            reason, entry = consider(k,d["candidate"],lineage,expected=d["normalized_candidate"])
            if reason not in ("embargoed","known","added"):
                raise ValueError(f"Pilot discovery failed independent re-verification: {reason}")
            counts["pilot_"+reason] += 1
            if entry and entry["outside_mutation_menu"]:
                new_pivots.append((k,entry["normalized_candidate"]))
            decisions.write(json.dumps(dict(**lineage,input_key=k,candidate=d["candidate"],result=reason))+"\n")

        for k,dst in [*new_pivots,*old_pivots]:
            pivot = bank[k,dst]
            counts["pivots"] += 1
            opts, keys = keyed_menu(train[k],pivot["candidate"],norm,verifier)
            rng = random.Random(stable_seed(args.seed,"grow-training-bank",k,dst))
            for j in range(1,args.draws_per_pivot+1):
                available = [t for t in opts if keys[t] not in found[k]]
                if not available:
                    break
                text = rng.choice(available)
                lineage = dict(kind="pivot_mutation",parent_id=pivot["example_id"],parent_key=dst,ordinal=j)
                reason, entry = consider(k,text,lineage)
                counts["mutation_"+reason] += 1
                if entry and entry["outside_mutation_menu"]:
                    counts["mutation_outside_root_menu"] += 1
                decisions.write(json.dumps(dict(**lineage,input_key=k,candidate=text,result=reason))+"\n")
        decisions.close()
        write_bank(out,bank.values(),train_inputs=train,embargoed_keys=excluded,embargoed_groups=held_groups)
        decisions_path = out.with_suffix(".growth.jsonl")
        (directory/"decisions.jsonl").replace(decisions_path)
    require_preserved = {r["example_id"] for r in initial}
    published = list(read_rows(out))
    if not require_preserved.issubset(r["example_id"] for r in published):
        raise ValueError("Existing examples were lost during bank expansion")
    report = dict(complete=True,settings=binding,original=len(initial),expanded=len(published),added=len(published)-len(initial),
                  selected_old_pivots=len(old_pivots),new_pilot_pivots=len(new_pivots),counts=dict(counts),
                  sha256=digest(out),decisions_sha256=digest(decisions_path))
    write(out.with_suffix(".report.json"),report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("initial","embargo","data","pilot-draws","pilot-report","output","classes","normalizer","release"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--normalizer-runtime",type=Path)
    p.add_argument("--semantic-classes",type=Path)
    p.add_argument("--expected-pilot-sha256")
    p.add_argument("--old-pivots",type=int,default=32)
    p.add_argument("--draws-per-pivot",type=int,default=16)
    p.add_argument("--seed",type=int,default=81377)
    args = p.parse_args()
    if args.old_pivots < 0 or args.draws_per_pivot < 1:
        p.error("Invalid pivot or proposal budget")
    print(json.dumps(expand(args)),flush=True)


if __name__=="__main__":
    main()
