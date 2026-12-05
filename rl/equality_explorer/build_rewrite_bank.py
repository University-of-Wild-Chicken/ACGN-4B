"""Rebuild a verified retrieval bank from mined training inputs and a direct-RLVR training ledger."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .mutation_membership import normalize_menu
from . import transfer_check
from .discovery_audit import native_status
from .exclusion_mutation import mutation_menu
from .open_novelty import classify, INFRA
from .qlora_oracle import verify_build
from .rewrite_normalizer import RewriteNormalizer
from .rewrite_retrieval import contextual_key, make_entry, read_rows, write_bank, write_rows
from .score_exclusion import checked_native, digest, write
from .train import stable_seed
from .verifier import Verifier


def read(path):
    return json.loads(path.read_bytes())


def candidates(record, successes):
    opts = mutation_menu(record["context"], record["source"], proposal_limit=10)
    seed = stable_seed(7493, "train-mining", record["id"], "uniform_menu")
    mining = random.Random(seed).choices(opts, k=8) if opts else [record["source"]] * 8
    collected = defaultdict(list)
    for slot, text in enumerate(mining, 1):
        collected[text].append(dict(kind="seeded_mutation", ordinal=slot, seed=seed))
    for text, lineage in successes:
        collected[text].append(lineage)
    return collected


def build(args):
    cohort, target = args.cohort, args.output
    normalizer_dir = args.normalizer or cohort / "normalizer"
    data = cohort/"dataset/examples.jsonl"
    selection = cohort/"selection/selected.jsonl"
    select_report = read(selection.with_name("report.json"))
    direct = args.training/"training.jsonl"
    parent = read(args.training/"report.json")
    if (not select_report["complete"] or select_report["split"] != "train"
            or select_report["dataset_sha256"] != digest(data)
            or select_report["selected_sha256"] != digest(selection)
            or not parent["complete"] or parent["updates"] != 706 or parent["ledger_sha256"] != digest(direct)):
        raise ValueError("Training ledger or sealed selection identity mismatch")
    verify_build(args.classes, normalizer_dir, args.release)
    train, teachers, memberships = {}, defaultdict(set), defaultdict(set)
    held_keys, held_groups = set(), set()
    for row in read_rows(data):
        key = contextual_key(row)
        if row["split"] == "train":
            record = {k:row[k] for k in ("id", "context", "source", "group", "origin", "split")}
            train.setdefault(key, dict(record, input_key=key))
            teachers[key].add(row["target"])
            memberships[key].add(row["group"])
        else:
            # Only embargo identities are read from evaluation rows.
            held_keys.add(key)
            held_groups.add(row["group"])
    selected = {r["input_key"]:r["id"] for r in read_rows(selection)}
    pilot_train = list(read_rows(args.pilot_train))
    if any(r["input_key"] != contextual_key(r) or r["input_key"] not in train for r in pilot_train):
        raise ValueError("Pilot train schedule does not consist of training inputs")
    reserve = {k for k in selected if int(sha256(("feedback-audit-v1:"+k).encode()).hexdigest(),16)%5==0}
    ambiguous = {k for k,m in memberships.items() if len(m)>1}
    pilot_keys = {r["input_key"] for r in pilot_train}
    acquisition_embargo = held_keys | reserve | pilot_keys
    embargo = acquisition_embargo | ambiguous
    direct_candidates = defaultdict(list)
    total_steps = 0
    for step in read_rows(direct):
        key = step["input_key"]
        if step["id"] != selected[key] or train[key]["id"] != step["id"] or step["step"] != total_steps+1:
            raise ValueError("Direct training row outside the sealed training schedule")
        total_steps += 1
        for ordinal, answer in enumerate(step["scores"], 1):
            if answer["training_reward"]["novelty_decision"]=="first_normalized_nonteacher":
                direct_candidates[key].append((answer["candidate"], dict(kind="direct_rlvr", step=step["step"],
                                               ordinal=ordinal, ledger_sha256=parent["ledger_sha256"])))
    if total_steps != parent["updates"]:
        raise ValueError("Incomplete direct training ledger")
    normalizer = RewriteNormalizer
    if args.normalizer_runtime:
        spec = importlib.util.spec_from_file_location("bank_normalizer_runtime",args.normalizer_runtime)
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
        normalizer = ext.bind()
    counts, decisions = Counter(), Counter()
    entries = []
    with ExitStack() as stack:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(stack.enter_context(TemporaryDirectory(dir=target.parent)))
        verify = stack.enter_context(Verifier(args.classes,args.release,60))
        norm = stack.enter_context(normalizer(normalizer_dir,args.release))
        wider = transfer_check.Worker(transfer_check.build(tmp,args.release),60)
        stack.callback(wider.close)
        for key, identifier in sorted(selected.items()):
            row = train[key]
            if row["id"] != identifier:
                raise ValueError("Sealed source ID mismatch")
            if key in acquisition_embargo or row["group"] in held_groups:
                continue
            counts["searched_inputs"] += 1
            ctx, src = row["context"], row["source"]
            source_norm = norm.normalize(ctx,src)
            teacher_norms = [norm.normalize(ctx,t) for t in teachers[key]]
            if source_norm.get("unresolved_obligations") or any(t.get("unresolved_obligations") for t in teacher_norms):
                raise ValueError("Unresolved training reference")
            teacher_keys = {n["normalized_sha256"] for n in teacher_norms}
            menu_keys = None
            found = set()
            for text, provenance in candidates(row,direct_candidates.get(key,[])).items():
                counts["fresh_scope3_pairs"] += 1
                verdict = checked_native(verify,row,text,args.semantic_classes)
                if verdict["status"] in INFRA:
                    raise RuntimeError((row["id"],text,verdict))
                if not classify(verdict,0.)["novelty_eligible"]:
                    decisions["scope3_or_candis"] += 1
                    continue
                dst = norm.normalize(ctx,text)
                normalized = dst["normalized_sha256"]
                if normalized==source_norm["normalized_sha256"] or normalized in teacher_keys or dst.get("unresolved_obligations"):
                    decisions["input_teacher_or_unresolved"] += 1
                    continue
                if normalized in found:
                    decisions["alternative_spelling_of_verified_pair"] += 1
                    continue
                checks = wider.check(dict(row,candidate=text))["checks"]
                if any(c["status"] in ("ERROR","TIMEOUT") for c in checks):
                    checks = wider.check(dict(row,candidate=text))["checks"]
                if any(c["status"] in ("ERROR","TIMEOUT") for c in checks):
                    raise RuntimeError(("wider_scope_infrastructure",row["id"],text,checks))
                if not native_status(checks):
                    decisions["larger_scope_refuted"] += 1
                    continue
                if menu_keys is None:
                    mapping, unresolved = normalize_menu(
                        mutation_menu(ctx, src), ctx, norm.normalize, lambda option: verify.score(ctx, src, option))
                    menu_keys = set(mapping.values())
                found.add(normalized)
                entries.append(make_entry(row,text,source_norm=source_norm,candidate_norm=dst,teacher_keys=teacher_keys,
                                          verification=verdict,checks=checks,menu_keys=menu_keys,unresolved_menu=unresolved,provenance=provenance))
                decisions["verified"] += 1
            if counts["searched_inputs"] % 75 == 0:
                print(f"Verified {counts['searched_inputs']} training inputs, {len(entries)} pairs",flush=True)
    accepted = len(entries)
    entries = [e for e in entries if e["input_key"] not in ambiguous]
    write_bank(target, entries, train_inputs=train, embargoed_keys=embargo, embargoed_groups=held_groups)
    write_rows(target.with_suffix(".embargo.jsonl"), (
        dict(input_key=k, reasons=sorted(name for name,keys in (("nontrain",held_keys),("prior_reserve",reserve),
             ("ambiguous_group",ambiguous),("pilot_train",pilot_keys)) if k in keys)) for k in sorted(embargo)))
    report = dict(complete=True, index_sha256=digest(target), dataset_sha256=digest(data), selected_sha256=digest(selection),
                  training_ledger_sha256=digest(direct), direct_adapter_sha256=parent["adapter_sha256"],
                  pilot_train_sha256=digest(args.pilot_train), embargo_sha256=digest(target.with_suffix(".embargo.jsonl")),
                  normalizer_build_sha256=digest(normalizer_dir/"build.json"),
                  normalizer_runtime_sha256=digest(args.normalizer_runtime) if args.normalizer_runtime else None,
                  strict_class_sha256=digest(args.classes/"explorer/EqualityVerifier.class"),
                  semantic_class_sha256=digest(args.semantic_classes/"explorer/SemanticVerifier.class") if args.semantic_classes else None,
                  transfer_source_sha256=digest(Path(transfer_check.__file__).with_name("TransferCheck.java")),
                  builder_sha256=digest(Path(__file__)), retrieval_sha256=digest(Path(__file__).with_name("rewrite_retrieval.py")),
                  entries=len(entries), inputs=len({e["input_key"] for e in entries}), group_count=len({e["group"] for e in entries}),
                  outside_menu=sum(e["outside_mutation_menu"] for e in entries), selected_inputs=len(selected),
                  heldout_keys=len(held_keys), prior_reserve_keys=len(reserve), ambiguous_group_keys=len(ambiguous), ambiguous_selected_entries_removed=accepted-len(entries), pilot_train_keys=len(pilot_train),
                  by_source={kind:sum(any(p["kind"]==kind for p in e["provenance"]) for e in entries)
                             for kind in ("direct_rlvr","seeded_mutation")}, decisions=decisions, counts=counts)
    write(target.with_suffix(".report.json"), report)
    print(json.dumps(report), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort","training","classes","release","pilot-train","output"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--normalizer", type=Path)
    p.add_argument("--normalizer-runtime", type=Path)
    p.add_argument("--semantic-classes", type=Path)
    build(p.parse_args())


if __name__ == "__main__":
    main()
