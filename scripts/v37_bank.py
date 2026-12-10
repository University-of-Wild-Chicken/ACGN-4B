#!/usr/bin/env python3
"""Recheck the frozen training-only BM25 bank with v3.7, retaining its verified examples."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from replicate import ROOT, digest, jsonl, prepare, read
from rl.equality_explorer import transfer_check
from rl.equality_explorer.discovery_audit import native_status
from rl.equality_explorer.exclusion_mutation import mutation_menu
from rl.equality_explorer.mutation_membership import normalize_menu
from rl.equality_explorer.open_novelty import classify
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.rewrite_retrieval import contextual_key, make_entry, validate_entry
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build
from escape_families.cohort import emit_gzip

STUDY = ROOT / "evidence/v3.7/full-menu-multiseed"
RELEASE = ROOT / ".deps/acgn-v3.7"
BUILD = ROOT / "build/v3.7"
CLASSES = BUILD / "verifier/classes"
SEMANTIC = BUILD / "semantic/classes"
NORMALIZER = BUILD / "normalizer"
COMMIT = "f80b6012ba8082c8ec1c8f826276e78a35e8d434"


def rebuild(work, out):
    receipt = verify_build(CLASSES, NORMALIZER, RELEASE)
    if receipt["build"]["acgn"]["commit"] != COMMIT:
        raise ValueError("Wrong native baseline")
    inputs = work / "inputs"
    prepare(inputs)
    train, teachers, held, held_groups = {}, defaultdict(set), set(), set()
    for row in jsonl(inputs / "cohort/dataset/examples.jsonl"):
        key = contextual_key(row)
        if row["split"] == "train":
            teachers[key].add(row["target"])
            train[row["id"]] = row
        else:
            held.add(key)
            held_groups.add(row["group"])
    old = ROOT / "evidence/v3.6/initial-bank.jsonl.gz"
    raw = gzip.decompress(old.read_bytes())
    old_hash = sha256(raw).hexdigest()
    old_report = read(old.with_name("training-bank.json"))["build_report"]
    if old_hash != old_report["index_sha256"] or len(held) != 649:
        raise ValueError("Incorrect frozen training candidate pool")
    retained, counts, verified, proofs = [], Counter(), set(), []
    context_cache = {}
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        wide = transfer_check.Worker(transfer_check.build(tmp, RELEASE), 60)
        stack.callback(wide.close)
        strict = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        for e in map(json.loads, raw.splitlines()):
            validate_entry(e)
            k, ctx, src, text = (e[f] for f in ("input_key","context","source","candidate"))
            if k in held or e["group"] in held_groups or any(
                e[field] != train[e["id"]][field] for field in ("source","context","split","group")
            ):
                raise ValueError("Wrong training source")
            if k not in context_cache:
                source = norm.normalize(ctx, src)
                answers = [norm.normalize(ctx,t) for t in sorted(teachers[k])]
                if not answers or any(a.get("unresolved_obligations") for a in [source,*answers]):
                    raise ValueError("Unresolved training source or teacher")
                mapping, unresolved_menu = normalize_menu(mutation_menu(ctx, src), ctx, norm.normalize,
                                                          lambda t: strict.score(ctx, src, t))
                context_cache[k] = source, sorted({a["normalized_sha256"] for a in answers}), set(mapping.values()), unresolved_menu
            source, exclusions, menu, unresolved_menu = context_cache[k]
            dst = norm.normalize(ctx, text)
            n = dst["normalized_sha256"]
            v = checked_native(strict, e, text, SEMANTIC)
            if v['status'] in {"WORKER_ERROR","TIMEOUT","MODULE_ERROR","REWARDER_ERROR","SOLVER_ERROR","ERROR","INVALID_SOURCE"}:
                raise RuntimeError((k,text,v))
            w = None
            if v.get("canonical_status") == "CANONICAL_ERROR":
                reason = "unresolved_candis"
            elif not classify(v, 0.)["novelty_eligible"]:
                reason = "recognized_candis" if v.get("accepted") and (v.get("canonical_equal") or v.get("command_rules")) else "scope3_rejection"
            elif n == source['normalized_sha256'] or n in exclusions or dst.get("unresolved_obligations"):
                reason = "excluded_or_unresolved"
            else:
                w = wide.check({**e,"candidate":text})["checks"]
                if any(c["status"] in {"ERROR","TIMEOUT"} for c in w):
                    w = wide.check({**e,"candidate":text})["checks"]
                if any(c["status"] in {"ERROR","TIMEOUT"} for c in w):
                    raise RuntimeError((k,text,w))
                reason = "verified" if native_status(w) else "wider_refuted"
            public = None
            if reason == "verified":
                fresh = make_entry(e,text,source_norm=source,candidate_norm=dst,teacher_keys=exclusions,
                                   verification=v,checks=w,menu_keys=menu,unresolved_menu=unresolved_menu,
                                   provenance=e["provenance"])
                if (k,n) in verified:
                    reason = "duplicate"
                else:
                    verified.add((k,n))
                    # Preserve the historical stable tie-break id when every prompt-visible field matches.
                    same = all(e[f] == fresh[f] for f in ("normalized_candidate","outside_mutation_menu"))
                    public = e if same else fresh
                    retained.append(public)
                    counts["original_example_ids_retained"] += int(same)
            counts[reason] += 1
            proofs.append(dict(input_key=k,candidate=text,old_example_id=e["example_id"],normalized_candidate=n,
                               scope3=v,scopes4_5=w,normalized_source=source["normalized_sha256"],
                               teachers=exclusions,decision=reason,retained_example_id=public["example_id"] if public else None))
            if len(proofs) % 100 == 0:
                print(f"Checked {len(proofs)} training examples, retained {len(retained)}",flush=True)
    if len(proofs) != old_report["entries"] or not retained:
        raise ValueError("Incomplete bank qualification")
    out.mkdir(exist_ok=True, parents=True)
    emit_gzip(out / "initial-bank.jsonl.gz", retained)
    emit_gzip(out / "native.jsonl.gz", proofs)
    current_sha = sha256(gzip.decompress((out/"initial-bank.jsonl.gz").read_bytes())).hexdigest()
    result = dict(acgn=COMMIT, candidate_pool_sha256=old_hash, historical_bank_receipt=digest(old.with_name("training-bank.json")),
                  intake="Every archived training-only BM25 example, without additional candidates",
                  verifier_sha256=digest(CLASSES.parent / "build.json"), normalizer_sha256=digest(NORMALIZER/"build.json"),
                  heldout_input_or_group_overlap=0, heldout_keys=len(held), heldout_groups=len(held_groups),
                  producer_sha256=digest(Path(__file__)), native_sha256=digest(out/"native.jsonl.gz"),
                  bank_gzip_sha256=digest(out / "initial-bank.jsonl.gz"),
                  build_report=dict(index_sha256=current_sha,entries=len(retained),inputs=len({e["input_key"] for e in retained}),
                                    candidate_examples=len(proofs),decisions=counts))
    (out / "training-bank.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=STUDY / "retrieval")
    args = parser.parse_args()
    rebuild(args.work.resolve(), args.output.resolve())
