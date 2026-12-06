#!/usr/bin/env python3
"""Match concrete, type-checked Alloy formula pairs to explicit polymorphic Lean laws."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROOF = ROOT / "proofs/EscapeLaws.lean"
FAMILIES = (
    "differenceExchange",
    "equalityAsInclusions",
    "inclusionAsEmptyDifference",
    "disjointAsPointwiseExclusion",
    "existsAbsorbedByNonempty",
    "changeAbsorbedDisjunct",
    "nonemptyGuardOnUniversal",
    "implicationAsDisjunction",
    "universalAsNoCounterexample",
)


def ordinary(t):
    """Keep only relational operands whose membership has plain set semantics."""
    tag = t[0]
    if tag.startswith(("sig:", "field:", "bound:")) or tag == "const:IDEN:0:":
        return len(t) == 1
    return tag in {
        "ARROW",
        "JOIN",
        "PLUS",
        "MINUS",
        "INTERSECT",
        "DOMAIN",
        "RANGE",
        "TRANSPOSE",
        "CLOSURE",
        "RCLOSURE",
    } and all(ordinary(x) for x in t[1:])


def unbind(t):
    """Move a plain relational term outside one binder if it is independent of that binder."""
    if not ordinary(t):
        return None
    if t[0].startswith("bound:"):
        n = int(t[0].split(":")[1])
        return [f"bound:{n-1}"] if n > 1 else None
    children = [unbind(x) for x in t[1:]]
    return None if any(x is None for x in children) else [t[0], *children]


def first_domain(t, op):
    if t[0] == "qt:" + op and len(t) >= 3:
        d = t[1]
        if d[0] == "decl:1:false:false:false" and len(d) == 2 and d[1][0] == "ONEOF":
            domain = d[1][1]
            if ordinary(domain):
                return domain
    return None


def inclusion(t):
    if t[0] == "IN" and all(ordinary(x) for x in t[1:]):
        return t[1], t[2]
    domain = first_domain(t, "ALL")
    if domain is not None and len(t) == 3 and t[2][0:2] == ["IN", ["bound:1"]]:
        rhs = unbind(t[2][2])
        if rhs is not None:
            return domain, rhs
    return None


def absorbed_domain(t):
    if t[0] == "OR" and len(t) == 3:
        for s, ex in ((t[1], t[2]), (t[2], t[1])):
            domain = first_domain(ex, "SOME")
            if domain is not None and s == ["SOME", domain]:
                return domain
    return None


def direct_rules(a, b):
    """The external bindings, sibling expressions and simultaneous proof substitutions must agree."""
    inc, other = inclusion(a), inclusion(b)
    if inc:
        x, y = inc
        if other and x[0] == "MINUS" and other == (["MINUS", x[1], y], x[2]):
            yield "differenceExchange"
        if b == ["NO", ["MINUS", x, y]]:
            yield "inclusionAsEmptyDifference"
    if a[0] == "EQUALS" and all(ordinary(x) for x in a[1:]) and b[0] == "AND" and len(b) == 3:
        expected = (a[1], a[2]), (a[2], a[1])
        if tuple(inclusion(x) for x in b[1:]) in (expected, expected[::-1]):
            yield "equalityAsInclusions"
    if (
        a[0] == "NO"
        and a[1][0] == "INTERSECT"
        and len(b) == 3
        and first_domain(b, "ALL") is not None
    ):
        body = b[-1]
        if body[0] == "NOT_IN":
            pred = body[1:]
        elif body[0] == "NOT" and body[1][0] == "IN":
            pred = body[1][1:]
        else:
            pred = []
        if len(pred) == 2 and pred[0] == ["bound:1"]:
            sides = first_domain(b, "ALL"), unbind(pred[1])
            if tuple(a[1][1:]) in (sides, sides[::-1]):
                yield "disjointAsPointwiseExclusion"
    absorbed = absorbed_domain(a)
    if absorbed is not None:
        if b == ["SOME", absorbed]:
            yield "existsAbsorbedByNonempty"
        if a != b and absorbed_domain(b) == absorbed:
            yield "changeAbsorbedDisjunct"
    if a[0] == "IMPLIES":
        domain = first_domain(b, "ALL")
        if domain is not None and a[1] == ["SOME", domain] and a[2] == b:
            yield "nonemptyGuardOnUniversal"
        if b in (["OR", ["NOT", a[1]], a[2]], ["OR", a[2], ["NOT", a[1]]]):
            yield "implicationAsDisjunction"
    if first_domain(a, "ALL") is not None and len(a) == 3 and b == ["qt:NO", a[1], ["NOT", a[2]]]:
        yield "universalAsNoCounterexample"


def matched_rules(a, b):
    path = []
    while a != b:
        for law in sorted(set(direct_rules(a, b)) | set(direct_rules(b, a))):
            yield law, list(path)
        if a[0] != b[0] or len(a) != len(b):
            break
        differences = [i for i in range(1, len(a)) if a[i] != b[i]]
        if len(differences) != 1:
            break
        child = differences[0]
        if a[0] not in ("AND", "OR", "IMPLIES", "IFF", "NOT"):
            if not a[0].startswith("qt:") or child != len(a) - 1:
                break
        path.append(child)
        a, b = a[child], b[child]


def report(cases):
    proofs = PROOF.read_text()
    if any(("theorem " + law + " ") not in proofs for law in FAMILIES):
        raise ValueError("Missing referenced Lean theorem")
    matched = []
    groups = defaultdict(list)
    for row in cases:
        for law, path in matched_rules(row["source_tree"], row["candidate_tree"]):
            matched.append(dict(pair_id=row["pair_id"], theorem=law, child_path=path))
            groups[law].append(row)

    def stats(rs):
        return dict(
            pairs=len({r["pair_id"] for r in rs}),
            inputs=len({r["input_key"] for r in rs}),
            human_parent_clusters=len({r["human_parent"] for r in rs}),
            human_off_menu_pairs=len({r["pair_id"] for r in rs if r["human_neural_off_menu"]}),
            hybrid_only_pairs=len({r["pair_id"] for r in rs if r["hybrid_only"]}),
        )

    return dict(
        theorems_sha256=hashlib.sha256(PROOF.read_bytes()).hexdigest(),
        totals=stats([r for group in groups.values() for r in group]),
        families={law: stats(groups[law]) for law in FAMILIES},
        matches=matched,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pairs", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    with gzip.open(args.pairs, "rt") as f:
        result = report(map(json.loads, f))
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
