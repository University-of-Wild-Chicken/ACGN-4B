#!/usr/bin/env python3
"""Test whether removing the generator's Boolean wrapper is itself a verified off-menu pivot."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
from pathlib import Path
import re
import tempfile

from audit_pivot32 import INPUTS, ROOT, decision, eligible_at_three, file_hash, indexed, payload_hash, read, require, rows
from pivot_attrition import input_key, sealed_support
from replicate import CLASSES, NORMALIZER, RELEASE, SEMANTIC
from rl.equality_explorer import transfer_check
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from rl.equality_explorer.score_exclusion import checked_native
from rl.equality_explorer.verifier import Verifier
from rl.equality_explorer.verifier_build import verify_build

GUARD = r"\(some [SF][0-9]+\)"
PATTERNS = {"implication": rf"\({GUARD} implies (.+)\)",
            **{template: rf"\((.+) {op} {GUARD}\)"
               for template, op in (("conjunction", "and"), ("disjunction", "or"), ("biconditional", "iff"))}}


def run(raw_path):
    schedule = list(rows(INPUTS / "schedules/heldout.jsonl"))
    data = indexed(rows(INPUTS / "cohort/dataset/examples.jsonl"), "id")
    base = ROOT / "evidence/v3.6/pivot-search-32"
    ref_path = base / "audit/references.json"
    require(file_hash(ref_path) == read(base / "audit/receipt.json")["audit_files"]["references.json"],
            "Reference keys differ from the original native audit")
    refs = read(ref_path)
    supports = sealed_support(base)
    ext = ROOT / "evidence/v3.6/exploration-budgets"
    model_path = ext / "model32/draws.jsonl"
    model_receipt = read(ext / "model32/summary.json")
    require(model_receipt["complete"] and model_receipt["inputs"] == len(schedule) == 649
            and payload_hash(model_path) == model_receipt["draws_sha256"] == read(ext / "audit/pure/receipt.json")["draw_bytes_sha256"],
            "Model discovery stream differs from independent native replay")
    model_hits = defaultdict(dict)
    for d in rows(model_path):
        if d["discovery"]:
            model_hits[d["input_key"]][d["normalized_candidate"]] = d["ordinal"]
    counts = defaultdict(Counter)
    verify_build(CLASSES, NORMALIZER, RELEASE)
    with ExitStack() as stack:
        norm = stack.enter_context(RewriteNormalizer(NORMALIZER, RELEASE))
        verifier = stack.enter_context(Verifier(CLASSES, RELEASE, 60))
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        wider = transfer_check.Worker(transfer_check.build(temp, RELEASE), 60)
        stack.callback(wider.close)
        out = stack.enter_context(raw_path.open("w"))
        for r in schedule:
            if r["origin"] != "synthetic":
                continue
            doc = data[r["id"]]
            k, template = r["input_key"], doc["template"]
            m = re.fullmatch(PATTERNS[template], r["source"])
            require(m, "Does not match the registered generator")
            inner = m.group(1)
            require(input_key(dict(context=r["context"], source=inner)) == input_key(data[doc["parent_id"]]),
                    "Unwrapped predicate fails alpha alignment with human parent")
            n = norm.normalize(r["context"], inner)
            dest = n["normalized_sha256"]
            v = checked_native(verifier, r, inner, SEMANTIC)
            require(v["typed"] and v["candidate_ast_sha256"] == n["ast_sha256"]
                    and not v["status"].endswith("ERROR"), "Incomplete native guard probe")
            case = dict(input_key=k, candidate=inner, normalized_candidate=dest, unresolved=n.get("unresolved_obligations", []),
                        scope3=v, scopes4_5=None)
            if eligible_at_three(case, refs[k]):
                case["scopes4_5"] = wider.check({**r, "candidate": inner})["checks"]
            result = decision(case, refs[k])
            require(result != "unresolved", "Unresolved guard probe")
            support = supports[k]
            outside_menu = dest not in support
            pivot = outside_menu and result == "verified"
            found = model_hits[k].get(dest)
            for section in ("all", template):
                counts[section].update(tested=1, positive_scope3=v["status"] == "BOUNDED_EQUIVALENT",
                                       eligible_pivot=pivot, exactly_recovered_at8=bool(pivot and found and found <= 8),
                                       exactly_recovered_at32=bool(pivot and found))
                for budget in (8, 32):
                    hits = {k for k, slot in model_hits[r["input_key"]].items() if slot <= budget and k not in support}
                    counts[section][f"inputs_with_any_model_pivot_at{budget}"] += bool(hits)
                    counts[section][f"inputs_with_other_model_pivot_at{budget}"] += bool(hits - {dest})
            case.update(template=template, human_parent_id=doc["parent_id"], outside_menu=outside_menu,
                        positive=pivot, recovered_at=found)
            out.write(json.dumps(case, sort_keys=True) + "\n")
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, required=True)
    cli.add_argument("--summary", type=Path, required=True)
    args = cli.parse_args()
    args.summary.write_text(json.dumps(run(args.ledger), indent=2, sort_keys=True) + "\n")
