#!/usr/bin/env python3
"""Trace direct model attempts back to native verifier outcomes and to their source predicates."""
import argparse
import gzip
from collections import Counter, defaultdict
import json
import sys
from pathlib import Path

from audit_pivot32 import (COMMIT, INPUTS, MATCHED, ROOT, decision, indexed, load_ledger, outside,
                           payload_hash, read, require, rows)
from pivot_budget_table import base_evidence, supplement, verify_generation

sys.path.insert(0, str(ROOT))
from rl.equality_explorer.data import alpha_key, digest
from rl.equality_explorer.vocab import lex


def input_key(row):
    return digest(alpha_key(row["context"] + " " + row["source"]))


def sealed_support(base):
    menu_path = base / "menus/menus.jsonl"
    extra_path = base / "menus/raw-extra-options.jsonl"
    protocol = read(base / "search/protocol.json")
    receipt = read(base / "menus/summary.json")
    require(protocol["acgn_commit"] == receipt["acgn"] == COMMIT, "Changed menu release")
    for path, expected in ((menu_path, protocol["menu_sha256"]), (extra_path, receipt["raw_extra_sha256"]),
                           (INPUTS / "schedules/heldout.jsonl", protocol["schedule_sha256"]),
                           (INPUTS / "cohort/dataset/examples.jsonl", protocol["dataset_sha256"])):
        require(payload_hash(path) == expected, f"Frozen input differs: {path}")
    extra = indexed(rows(extra_path), "input_key")
    support = {}
    for k, m in indexed(rows(menu_path), "input_key").items():
        x = extra.pop(k, {})
        require(not m["unresolved_menu"] and not x.get("unresolved"), "Ambiguous original menu")
        support[k] = set(m["keys"].values()) | set(x.get("keys", {}).values())
    require(not extra and len(support) == protocol["inputs"], "Incomplete menu join")
    return support


def outcome(case, ref, support, seen):
    v = case["scope3"]
    norm = case["normalized_candidate"]
    result = decision(case, ref)
    if result == "verified":
        if norm in seen:
            return "repeated_verified"
        seen.add(norm)
        return "inside_menu" if norm in support else "pivot"
    if not v["typed"]:
        return v["status"].lower()
    if norm == ref["source"]:
        return "normalized_input"
    if norm in ref["teachers"]:
        return "normalized_teacher"
    if v["status"] != "BOUNDED_EQUIVALENT":
        return v["status"].lower()
    if v.get("canonical_equal") or v.get("command_rules"):
        return "candis"
    return "unresolved" if result == "unresolved" else "larger_scope_rejection"


def matched_direct_gates(inputs, refs):
    gates = {}
    paths = {"ordered": MATCHED / "scored/direct",
             "rloo_kl": ROOT / "evidence/v3.6/frontier/symmetric/scored"}
    for name, folder in paths.items():
        summary = read(folder / "summary.json")
        path = folder / "draws.jsonl"
        require(summary["complete"] and payload_hash(path) == summary["draws_sha256"], "Direct ledger changed")
        by_origin = defaultdict(Counter)
        for key, ds in load_ledger(path, inputs, 8).items():
            ref, tally = refs[key], by_origin[inputs[key]["origin"]]
            for d in ds:
                v, norm = d["verification"], d["normalized_candidate"]
                if not v["typed"]:
                    reason = "untyped"
                elif norm == ref["source"]:
                    reason = "normalized_input"
                elif norm in ref["teachers"]:
                    reason = "normalized_teacher"
                elif v["status"] == "BOUNDED_EQUIVALENT":
                    if outside(v):
                        reason = "equivalent_outside_candis_scope3"
                    elif v.get("canonical_equal") or v.get("command_rules"):
                        reason = "equivalent_recognized_by_candis"
                    else:
                        reason = "equivalent_undetermined_candis"
                else:
                    reason = v["status"].lower()
                tally[reason] += 1
        gates[name] = {"ledger_sha256": summary["draws_sha256"], "origins": by_origin}
    return gates


def analyze():
    base = ROOT / "evidence/v3.6/pivot-search-32"
    ext = ROOT / "evidence/v3.6/exploration-budgets"
    refs, cases = base_evidence(base)
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    train = list(rows(INPUTS / "schedules/train.jsonl"))
    data = indexed(rows(INPUTS / "cohort/dataset/examples.jsonl"), "id")
    pure = load_ledger(ext / "model32/draws.jsonl", inputs, 32)
    verify_generation(ext, inputs, pure)
    completions = indexed(rows(ext / "model32/generated.jsonl"), "input_key")
    cases = supplement(ext, base, ext / "audit", "pure", cases, pure)
    support = sealed_support(base)
    documents = {r["id"]: input_key(r) for r in data.values() if r["split"] == "test"}
    origins = sorted({r["origin"] for r in inputs.values()})
    require(inputs.keys() == refs.keys() == support.keys() == set(documents.values()), "Input join differs")
    counts, stages, statuses, family = (defaultdict(Counter) for _ in range(4))
    examples = defaultdict(dict)
    original_pivots = set()
    per_input = {}
    cutoffs = (1, 4, 8, 16, 32)
    for key, row in inputs.items():
        orig = row["origin"]
        ds = pure[key]
        menu = support[key]
        doc = data[row["id"]]
        parent = documents[doc["parent_id"]] if orig == "synthetic" else None
        cohort = row["group"].split("/")[0]
        template = doc.get("template")
        seen, typed_seen = set(), set()
        local, funnel, native_status = Counter(), Counter(), Counter()
        local_by_budget = {}
        for draw in ds:
            slot = draw["ordinal"]
            c = cases[key, draw["candidate"]]
            v, norm = c["scope3"], c["normalized_candidate"]
            reason = outcome(c, refs[key], menu, seen)
            local[reason] += 1
            native_status[v["status"]] += 1
            verified = reason in {"pivot", "inside_menu", "repeated_verified"}
            require(draw["discovery"] == (reason in {"pivot", "inside_menu"}), "Native decision differs")
            typed = v["typed"]
            if not completions[key]["stopped"][slot - 1]:
                funnel["reached_token_cap"] += 1
                funnel["untyped_at_token_cap"] += not typed
            if typed:
                funnel["typed_repeat"] += norm in typed_seen
                typed_seen.add(norm)
            fresh_body = typed and norm != refs[key]["source"] and norm not in refs[key]["teachers"]
            changed_equivalent = fresh_body and v["status"] == "BOUNDED_EQUIVALENT"
            if slot <= 8 and reason == "pivot":
                original_pivots.add((key, norm))
            funnel.update(draws=1, typed=typed, scope3_equivalent=v["status"] == "BOUNDED_EQUIVALENT",
                          changed_typed=typed and norm != refs[key]["source"],
                          nonteacher_changed_typed=fresh_body, nonteacher_changed_equivalent=changed_equivalent,
                          nonteacher_changed_equivalent_outside_candis=changed_equivalent and outside(v),
                          verified_occurrences=verified, distinct_verified=draw["discovery"], pivots=reason == "pivot")
            if slot <= 8 and orig == "alloy4fun" and reason in {"pivot", "counterexample", "candis", "normalized_input"}:
                ex = examples[reason]
                if len(ex) < 2 and key not in ex:
                    ex[key] = dict(group=row["group"], source=row["source"], candidate=draw["candidate"],
                                   ordinal=slot, native_status=v["status"])
            if slot in cutoffs:
                label = str(slot), orig
                counts[label].update(local)
                stages[label].update(funnel)
                statuses[label].update(native_status)
                family[(str(slot), orig, cohort)].update(inputs=1, hit=bool(funnel["pivots"]))
                local_by_budget[str(slot)] = {s: v for s, v in funnel.items() if v}
        per_input[key] = dict(origin=orig, group=cohort, template=template, parent=parent,
                              source_tokens=sum(1 for _ in lex(row["source"])), prefixes=local_by_budget)
    by_origin, paired, template_hits = {}, {}, {}
    for n in map(str, cutoffs):
        by_origin[n] = {}
        for orig in origins:
            eligible = [d for d in per_input.values() if d["origin"] == orig]
            inputs_at_stage = Counter()
            for d in eligible:
                inputs_at_stage.update({k: 1 for k in d["prefixes"][n] if k != "draws"})
            label = n, orig
            require(sum(counts[label].values()) == int(n)*len(eligible), "Outcome accounting")
            by_origin[n][orig] = dict(inputs=len(eligible), draws=dict(stages[label]), inputs_at_stage=inputs_at_stage,
                                      first_applicable_rejection_or_discovery=dict(counts[label]),
                                      raw_scope3_status=dict(statuses[label]),
                                      groups={c: v for (b, o, c), v in family.items() if (b, o) == label})
        # Several generated predicates can share an alpha-normalized human parent.
        # Aggregate to one pair per parent and disclose the number of generated children.
        families = defaultdict(list)
        templates = defaultdict(Counter)
        for key, d in per_input.items():
            if d["parent"]:
                families[d["parent"]].append((key, bool(d["prefixes"][n].get("pivots"))))
                templates[d["template"]].update(inputs=1, hit_inputs=bool(d["prefixes"][n].get("pivots")))
        concordance, one_child = Counter(), Counter()
        for parent, children in families.items():
            require(per_input[parent]["origin"] == "alloy4fun", "Invalid synthetic lineage")
            human_hit = bool(per_input[parent]["prefixes"][n].get("pivots"))
            for summary, found in ((concordance, any(hit for _, hit in children)), (one_child, min(children)[1])):
                label = ("both" if human_hit else "generated_only") if found else ("human_only" if human_hit else "neither")
                summary[label] += 1
        paired[n] = dict(linked_parents=len(families), generated_inputs=sum(map(len, families.values())),
                         max_children=max(map(len, families.values())), parent_outcomes=concordance,
                         one_child_per_parent_min_input_hash=one_child)
        template_hits[n] = templates
    archived = {(p["input_key"], p["parent_key"]) for p in rows(base / "audit/per-pivot.jsonl")}
    require(archived == original_pivots, "Pivot identities differ from the audited historical ledger")
    historic = read(ext / "origin-breakdown.json")["by_origin"]
    for o in origins:
        s = by_origin["8"][o]
        require((s["inputs_at_stage"]["pivots"], s["draws"]["pivots"]) ==
                (historic[o]["pivot_inputs"], historic[o]["eligible_pivots"]), "Historical pivot set differs")
    training_feedback = defaultdict(Counter)
    training_ledger = MATCHED / "training/direct/training.jsonl"
    report = read(MATCHED / "training/direct/report.json")
    train_sha = read(ROOT / "replication/inputs.json")["schedules/train.jsonl"]["sha256"]
    require(report["complete"] and report["updates"] == len(train) == 706 and report["draws"] == 5648
            and payload_hash(training_ledger) == report["ledger_sha256"]
            and payload_hash(INPUTS / "schedules/train.jsonl") == train_sha, "Training source changed")
    for i, (event, r) in enumerate(zip(rows(training_ledger), train, strict=True), 1):
        require((event["step"], event["input_key"], len(event["scores"])) == (i, r["input_key"], 8),
                "Training group differs")
        fb = training_feedback[r["origin"]]
        fb.update(inputs=1, draws=len(event["scores"]))
        fb["inputs_with_novelty_credit"] += any(s["training_reward"]["novelty_reward"] for s in event["scores"])
        for score in event["scores"]:
            fb.update(typed=score["verification"]["typed"], new_discovery=bool(score["training_reward"]["novelty_reward"]),
                      correct=bool(score["training_reward"]["correctness_reward"]))
    protocol = read(ext / "model32/protocol.json")
    return dict(acgn_commit=COMMIT, adapter=protocol["adapter_sha256"], heldout_sha256=protocol["schedule_sha256"],
                source_draw_sha256=payload_hash(ext / "model32/draws.jsonl"), by_budget=by_origin,
                paired_by_human_parent=paired, generated_by_template=template_hits, training=training_feedback,
                examples=examples, matched_direct_gate_counts=matched_direct_gates(inputs, refs), by_input=per_input)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--by-input", type=Path, help="Write the per-input breakdown as compressed JSON lines")
    args = cli.parse_args()
    report = analyze()
    per_input = report.pop("by_input")
    if args.by_input:
        with args.by_input.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as sink:
            for key, data in sorted(per_input.items()):
                sink.write((json.dumps(dict(input_key=key, **data), sort_keys=True) + "\n").encode())
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
