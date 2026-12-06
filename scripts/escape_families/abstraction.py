"""Generalize repeated subterms; independently require an SMT proof for every retained pattern.

This is a separate operation after StructuralAntiUnifier. It can check a hypothesis even when only
one parent supplied examples. It never assumes analogical similarity establishes validity.
"""

import json
from cluster import (
    annotate,
    compact,
    core,
    declared_guards,
    fingerprint,
    free_slots,
    match,
    support,
    verify_pattern,
)
from logic import names_and_constraints


def typed_subterms(t):
    yield t
    for c in t[1][1:]:
        yield from typed_subterms(c)


def marks(t):
    return {
        compact(node)
        for node in typed_subterms(t)
        if len(node[1]) > 1 and node[0] != "decl" and node[1][0] != "ONEOF"
    }


def abstract_pair(a, b, selected, decl):
    ids = {}

    def convert(t):
        s = compact(t)
        if s in selected or t[1][0].startswith("name:"):
            if s not in ids:
                ids[s] = f"?h{len(ids)}"
            return [t[0], [ids[s]]]
        return [t[0], [t[1][0], *[convert(x) for x in t[1][1:]]]]

    left, right = convert(a), convert(b)
    actual = {h: json.loads(s)[1] for s, h in ids.items()}
    deps = {h: sorted(free_slots(["term", node])) for h, node in actual.items()}
    guards = declared_guards(actual, decl)
    return left, right, deps, guards


def terms(row, whole):
    a, b, _, d = core(row)
    if not whole:
        return a, b, d
    dd = names_and_constraints(row["context"])
    a, b = [
        annotate(row[k + "_tree"], dd, row["input_key"])
        for k in ("source", "candidate")
    ]
    return a, b, 0


def candidates(cases, limit):
    cache = {}

    def checked(a, b, depth, selected, decl):
        l, r, deps, guards = abstract_pair(a, b, selected, decl)
        base = dict(
            left=l, right=r, outside_binders=depth, hole_free_debruijn_slots=deps
        )
        base_id = fingerprint(base)
        key = base_id, tuple(sorted(guards))
        if key not in cache:
            proof = verify_pattern(l, r, depth, limit, deps, guards, whole_holes=True)
            with_guards = sorted(proof.get("guards", []))
            model_id = fingerprint([base, with_guards])
            cache[key] = dict(**base, id=model_id, proof=proof)
        return cache[key]

    proved = {}
    for r in cases:
        decl = names_and_constraints(r["context"])
        for whole in (False, True):
            a, b, depth = terms(r, whole)
            all_marks = marks(a) & marks(b)

            def grade(h):
                return {"unconditionally_valid": 2, "declaration_guarded_valid": 1}.get(
                    h["proof"]["status"], 0
                )

            all_at_once = checked(a, b, depth, all_marks, decl)
            if grade(all_at_once) == 2:
                best = all_at_once
            else:
                chosen = set()
                best = checked(a, b, depth, chosen, decl)
                if grade(best) < grade(all_at_once):
                    best = all_at_once
                else:
                    for s in sorted(all_marks, key=lambda x: (-len(x), x)):
                        proposal = checked(a, b, depth, chosen | {s}, decl)
                        if grade(proposal) > 0 and grade(proposal) >= grade(best):
                            chosen.add(s)
                            best = proposal
            if grade(best):
                key = best["id"]
                if key not in proved:
                    proved[key] = dict(**best, seed_pairs=[])
                proved[key]["seed_pairs"].append(r["pair_id"])
                break
            if not whole and not r["core"]["frames"]:
                break
    return proved


def instantiation(rule, declarations, versions):
    """Recover the concrete substitutions and verify lexical dependencies and guards."""
    for scope, (a, b, depth) in zip(("edit", "whole"), versions):
        if depth != rule["outside_binders"]:
            continue
        bind = {}
        if not (match(rule["left"], a, bind) and match(rule["right"], b, bind)):
            continue
        if any(
            not free_slots(["term", v]) <= set(rule["hole_free_debruijn_slots"][h])
            for h, v in bind.items()
        ):
            continue
        if not {tuple(g) for g in rule["proof"].get("guards", [])} <= declared_guards(
            bind, declarations
        ):
            continue
        return dict(at=scope, bindings=bind)


def transfer_proofs(cases, rules):
    """A proved local equation lifts through its recorded unchanged context by congruence."""
    for r in cases:
        cl = r["classification"]
        if cl["category"] not in ("unresolved", "declaration_dependent_bounded"):
            continue
        forms = [terms(r, False), terms(r, True)]
        decl = names_and_constraints(r["context"])
        matching = (rule for rule in rules if r["pair_id"] in rule["match_ids"])
        for rule in sorted(
            matching,
            key=lambda v: (v["proof"]["status"] != "unconditionally_valid", v["id"]),
        ):
            fit = instantiation(rule, decl, forms)
            if fit is None:
                raise ValueError("Cannot reconstruct schema match")
            if rule["proof"]["status"] == "unconditionally_valid":
                if cl["relaxed_alloy"]["mismatch"]:
                    raise ValueError("Universal schema contradicts relaxed Alloy")
                label = "unconditional"
            elif cl["relaxed_alloy"]["mismatch"]:
                label = "declaration_dependent"
            else:
                continue
            cl["before_schema_transfer"] = cl["category"]
            cl["category"] = label
            cl["schema_transfer"] = dict(rule=rule["id"], **fit)
            cl["smt2"] = rule["proof"]["smt2"]
            break


def synthesize(cases, limit):
    rules = candidates(cases, limit)
    rows = {r["pair_id"]: r for r in cases}
    annotated = {}
    for key, r in rows.items():
        ds = names_and_constraints(r["context"])
        annotated[key] = (ds, [terms(r, False), terms(r, True)])
        r["abstraction_cover"] = None
    for rule in rules.values():
        found = []
        for key, (ds, versions) in annotated.items():
            if instantiation(rule, ds, versions) is not None:
                found.append(key)
        if not set(rule["seed_pairs"]) <= set(found):
            raise ValueError("Inferred pattern lost a seed under its guards")
        if rule["proof"]["status"] == "unconditionally_valid" and any(
            rows[k]["classification"]["relaxed_alloy"]["mismatch"] for k in found
        ):
            raise ValueError("Universal template contradicts relaxed Alloy")
        rule["match_ids"] = sorted(found)
        rule["support"] = support(found, rows)
    uncovered = set(i for rule in rules.values() for i in rule["match_ids"])
    cover = []
    while uncovered:

        def rank(k):
            rule = rules[k]
            ids = uncovered.intersection(rule["match_ids"])
            return (
                -len({rows[i]["human_parent"] for i in ids}),
                -len(ids),
                bool(rule["proof"].get("guards")),
                len(compact([rule["left"], rule["right"]])),
                k,
            )

        k = min(rules, key=rank)
        used = sorted(uncovered.intersection(rules[k]["match_ids"]))
        cover.append(dict(rule=k, new_ids=used, new_support=support(used, rows)))
        for i in used:
            rows[i]["abstraction_cover"] = k
        uncovered.difference_update(used)
    return dict(rules=sorted(rules.values(), key=lambda x: x["id"]), greedy_cover=cover)
