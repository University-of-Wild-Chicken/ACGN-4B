"""Attribute a concrete escape using unrestricted relations, declaration axioms, and guard implications."""

from logic import (
    AbstractEncoder,
    Encoder,
    Unsupported,
    inline_lets,
    names_and_constraints,
)


def relaxed_context(d, witness=None):
    carrier = "Carrier"
    fields = [
        f"{name}: "
        + (
            "set Carrier"
            if len(cols) == 2
            else " -> ".join([carrier] * (len(cols) - 1))
        )
        for name, cols in d["fields"].items()
    ]
    pieces = ["sig Carrier {" + ", ".join(fields) + "}"]
    pieces.extend(f"sig {name} in Carrier {{}}" for name in d["unary"])
    if witness:
        atoms = [f"Atom{i}" for i in range(witness["atoms"])]
        pieces.append(f"one sig {', '.join(atoms)} extends Carrier {{}}")
        facts = [f"Carrier = {' + '.join(atoms)}"]
        for k, vals in witness["relations"].items():
            if not vals:
                facts.append("no " + k)
            else:
                facts.append(
                    f"{k} = "
                    + " + ".join(
                        "(" + " -> ".join(atoms[j] for j in xs) + ")" for xs in vals
                    )
                )
        pieces.append("fact {" + "\n".join(facts) + "}")
    return "\n".join(pieces)


def guard_candidates(tree):
    if tree[0] not in ("AND", "OR", "IMPLIES", "IFF"):
        return []
    possible = []
    for i, sub in enumerate(tree[1:]):
        if sub[0] not in ("SOME", "NO") or not sub[1][0].startswith(("sig:", "field:")):
            continue
        others = [t for j, t in enumerate(tree[1:]) if i != j]
        if len(others) == 1:
            other = others[0]
        elif tree[0] in ("AND", "OR"):
            other = [tree[0], *others]
        else:
            continue
        possible.append((sub, other))
    return possible


def guard_check(e, trees, formula, ax):
    # Require a named multiplicity test as an outer guard. A shared compound requires a real wrapper change.
    for side in range(2):
        tree, opposite = trees[side], trees[1 - side]
        for guard, other in guard_candidates(tree):
            candidates = [("both reduce to guard", guard)]
            if not any(g == guard for g, _ in guard_candidates(opposite)):
                candidates.append(
                    ("guarded endpoint reduces to its other operand", other)
                )
            for name, sub in candidates:
                target = e.formula(e.term(sub))
                if e.query(formula[side] != target, ax)[0] != "unsat":
                    continue
                # Verify independently on each endpoint. Neither can be globally constant by the original native gate.
                if e.query(formula[1 - side] != target, ax)[0] != "unsat":
                    continue
                return dict(
                    status=name,
                    side=("source", "candidate")[side],
                    guard=guard,
                    survivor=sub,
                    smt2=[e.obligation(f != target, ax) for f in formula],
                )
    return None


def classify(row, request, limit):
    import z3

    d = names_and_constraints(row["context"])
    trees = [inline_lets(row[k + "_tree"]) for k in ("source", "candidate")]
    args = dict(id=row["pair_id"], source=row["source"], candidate=row["candidate"])
    generic = request(**args, context=relaxed_context(d), scope=5)
    result = dict(relaxed_alloy=generic)
    e = Encoder(d, limit)
    try:
        p, q = [e.formula(e.term(t)) for t in trees]
    except Unsupported as ex:
        result["abstracted_fragment"] = str(ex)
        e = AbstractEncoder(d, limit)
        p, q = [e.formula(e.term(t)) for t in trees]
        result["opaque_tests"] = sorted(e.opaque)
    diff = p != q
    verdict, model = e.query(diff, get_model=True)
    result["unrestricted"] = verdict
    if verdict == "unsat":
        result["smt2"] = e.obligation(diff)
    if verdict == "unsat":
        if generic["mismatch"]:
            raise ValueError(
                "Unrestricted proof contradicts Alloy counterexample: " + row["pair_id"]
            )
        guard = guard_check(e, trees, [p, q], [])
        result.update(
            category="vacuous_guard" if guard else "unconditional", guard=guard
        )
        return result
    # The arbitrary mathematical universe can have one or two atoms. Alloy at the measured
    # bitwidths includes at least eight Int atoms, even with no user signatures.
    if not generic["mismatch"] and any("sig:univ" in str(t) for t in trees):
        for count in (2, 3, 4, 8):
            atoms = e.vars(count)
            minimum = z3.Exists(atoms, z3.Distinct(*atoms))
            if e.query(diff, [minimum])[0] == "unsat":
                result.update(
                    category="universe_cardinality_dependent",
                    sufficient_universe_size=count,
                    smt2=e.obligation(diff, [minimum]),
                )
                return result
    ax = e.axioms()
    cond = e.query(diff, list(ax.values()))[0]
    result["declared_unbounded"] = cond
    concrete = generic["mismatch"]
    if model and not concrete and not result.get("opaque_tests"):
        if model["atoms"] <= 10:
            forced = request(
                **args, context=relaxed_context(d, model), scope=max(5, model["atoms"])
            )
            result["forced_relaxed_witness"] = forced
            concrete = forced["mismatch"]
    result["category"] = (
        "declaration_dependent"
        if concrete and cond == "unsat"
        else "declaration_dependent_bounded" if concrete else "unresolved"
    )
    if cond == "unsat" and concrete:
        # Deterministic deletion produces one sufficient irredundant set relative to this proof search.
        keep = list(ax)
        uncertain = False
        for name in list(keep):
            test = e.query(diff, [ax[k] for k in keep if k != name])[0]
            if test == "unsat":
                keep.remove(name)
            elif test == "unknown":
                uncertain = True
        result["sufficient_constraints"] = sorted(keep)
        result["smt2"] = e.obligation(diff, [ax[k] for k in keep])
        result["minimality_unresolved"] = uncertain
        result["guard"] = guard_check(e, trees, [p, q], [ax[k] for k in keep])
    elif cond == "unsat":
        result["reason"] = "declarations suffice; necessity unconfirmed"
    elif cond == "sat":
        result["reason"] = (
            "opaque abstraction admits a countermodel"
            if result.get("opaque_tests")
            else "counterexample to declaration encoding requires investigation"
        )
    return result
