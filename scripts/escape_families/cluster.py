"""Learn typed local equations with CanDis and check them over arbitrary shared metavariables."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
import z3

from logic import Encoder, Relation, Unsupported, names_and_constraints

BOOL = {
    "TRUE",
    "FALSE",
    "AND",
    "OR",
    "NOT",
    "IMPLIES",
    "IFF",
    "IN",
    "NOT_IN",
    "EQUALS",
    "NOT_EQUALS",
    "SOME",
    "NO",
    "ONE",
    "LONE",
    "GT",
}
SET_OP = {"PLUS", "MINUS", "INTERSECT", "CLOSURE"}
TYPES = {"B", "I", "decl"}


def compact(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def fingerprint(obj):
    return sha256(compact(obj).encode()).hexdigest()


def annotate(t, d, namespace, bound=()):
    """Resolved declaration names are independent across inputs and consistent across both sides of an equation."""
    tag, *kids = t
    if tag.startswith("qt:"):
        env = list(bound)
        ds = []
        for decl in kids[:-1]:
            spec = decl[0].split(":")
            dom = annotate(decl[1], d, namespace, env)
            ds.append(["decl", [decl[0], dom]])
            env.extend([dom[0]] * int(spec[1]))
        body = annotate(kids[-1], d, namespace, env)
        sort = "R" + str(len(env) - len(bound)) if tag == "qt:COMPREHENSION" else "B"
        return [sort, [tag, *ds, body]]
    if tag == "let":
        value = annotate(kids[0], d, namespace, bound)
        body = annotate(kids[1], d, namespace, (*bound, value[0]))
        return [body[0], [tag, value, body]]
    c = [annotate(v, d, namespace, bound) for v in kids]
    if tag.startswith("bound:"):
        sort = bound[-int(tag[6:])]
    elif tag.startswith(("sig:this/", "field:this/")):
        key = tag.split("/")[-1]
        field = key in d["fields"]
        sort = "R" + str(len(d["fields"][key])) if field else "R1"
        tag = "name:" + namespace + ":" + key
    elif tag == "sig:univ" or tag == "sig:none":
        sort = "R1"
    elif tag == "const:IDEN:0:":
        sort = "R2"
    elif tag.startswith("const:NUMBER:") or tag == "CARDINALITY":
        sort = "I"
    elif tag == "CAST2SIGINT":
        sort = "R1"
    elif tag in BOOL:
        sort = "B"
    elif tag in SET_OP or tag == "ONEOF":
        sort = c[0][0]
    elif tag == "DOMAIN":
        sort = c[1][0]
    elif tag == "ARROW" or tag == "JOIN":
        n = int(c[0][0][1:]) + int(c[1][0][1:]) - (2 if tag == "JOIN" else 0)
        sort = "R" + str(n)
    else:
        raise Unsupported("unknown resolved tree sort " + tag)
    return [sort, [tag, *c]]


def free_depth(tree, depth=0):
    sort, node = tree
    tag, *args = node
    if tag.startswith("bound:"):
        return max(0, int(tag[6:]) - depth)
    if tag.startswith("qt:"):
        free = 0
        for d in args[:-1]:
            free = max(free, free_depth(d, depth))
            depth += int(d[1][0].split(":")[1])
        return max(free, free_depth(args[-1], depth))
    if tag == "let":
        return max(free_depth(args[0], depth), free_depth(args[1], depth + 1))
    return max((free_depth(a, depth) for a in args), default=0)


def core(row):
    d = names_and_constraints(row["context"])
    a, b = [
        annotate(row[s + "_tree"], d, row["input_key"]) for s in ("source", "candidate")
    ]
    frames = []
    while a[0] == b[0] and a[1][0] == b[1][0] and len(a[1]) == len(b[1]):
        tag = a[1][0]
        diff = [i for i, (c, f) in enumerate(zip(a[1][1:], b[1][1:]), 1) if c != f]
        if len(diff) != 1 or tag == "let":
            break
        pos = diff[0]
        if tag.startswith("qt:") and pos != len(a[1]) - 1:
            break
        if tag.startswith("decl:"):
            break
        a1, b1 = a[1][pos], b[1][pos]
        if a1[0] != b1[0]:
            break
        frames.append([tag, pos - 1])
        a, b = a1, b1
    return a, b, frames, max(free_depth(a), free_depth(b))


def skeleton(t, depth):
    sort, node = t
    tag = node[0]
    if tag.startswith("name:"):
        tag = "symbol"
    if not depth:
        return [sort, tag, len(node) - 1]
    return [sort, tag, *[skeleton(c, depth - 1) for c in node[1:]]]


def lower(t):
    if len(t) != 2 or t[0].startswith("?"):
        raise Unsupported("unknown type for a structural hole")
    sort, node = t
    tag, *args = node
    if tag.startswith("?"):
        if not (sort == "B" or sort.startswith("R")):
            raise Unsupported("hole in declaration or integer syntax")
        return [tag + ":" + sort]
    if tag.startswith("name:"):
        raise Unsupported("input-specific identifier retained")
    return [tag, *[lower(a) for a in args]]


def free_slots(tree, depth=0):
    _, node = tree
    tag, *args = node
    if tag.startswith("bound:"):
        i = int(tag[6:]) - depth
        return {i} if i > 0 else set()
    if tag.startswith("qt:"):
        slots = set()
        for d in args[:-1]:
            slots.update(free_slots(d, depth))
            depth += int(d[1][0].split(":")[1])
        return slots | free_slots(args[-1], depth)
    if tag == "let":
        return free_slots(args[0], depth) | free_slots(args[1], depth + 1)
    return set().union(*(free_slots(a, depth) for a in args))


class SchemaEncoder(Encoder):
    def __init__(self, limit, dependencies):
        super().__init__(
            dict(unary=[], fields={}, singleton=[], primitive=[], subset=[]), limit
        )
        self.holes = {}
        self.dependencies = dependencies

    def term(self, t, env=()):
        tag = t[0]
        if not tag.startswith("?"):
            return super().term(t, env)
        ident, sort = tag.split(":")
        depths = self.dependencies[ident]
        if any(
            i > len(env) or env[-i].atom_tuple is None or len(env[-i].atom_tuple) != 1
            for i in depths
        ):
            raise Unsupported("non-atomic or unbound free variable of a hole")
        # Arbitrary functions of exactly these permitted lexical coordinates. A closed hole
        # is one arbitrary relation/predicate shared even when it occurs beneath different binders.
        atoms = tuple(env[-i].atom_tuple[0] for i in depths)
        arity = 0 if sort == "B" else int(sort[1:])
        key = ident, sort
        if key not in self.holes:
            name = f"{ident[1:]}_{sort}"
            self.holes[key] = z3.Function(
                name, *([self.atom] * (len(atoms) + arity)), self.bool
            )
        fun = self.holes[key]
        if sort == "B":
            return fun(*atoms)
        return Relation(arity, lambda xs: fun(*(atoms + xs)))


def declared_guards(bindings, decl):
    names = {
        k: v[0].split(":")[-1]
        for k, v in bindings.items()
        if len(v) == 1 and v[0].startswith("name:")
    }
    ancestors = {}
    parent = dict(decl["subset"])
    for name in decl["unary"]:
        chain = [name]
        while chain[-1] in parent:
            chain.append(parent[chain[-1]])
        ancestors[name] = chain
    unary = {k: v for k, v in names.items() if v in ancestors}
    facts = set()
    for k, name in unary.items():
        if name in decl["singleton"]:
            facts.update([("some", k), ("lone", k)])
        for kk, nn in unary.items():
            if k == kk:
                continue
            if nn in ancestors[name]:
                facts.add(("subset", k, kk))
            if ancestors[name][-1] != ancestors[nn][-1]:
                facts.add(("disjoint", *sorted([k, kk])))
    for k, name in names.items():
        if name in decl["fields"]:
            for i, col in enumerate(decl["fields"][name]):
                for kk, nn in unary.items():
                    if nn in ancestors[col]:
                        facts.add(
                            ("column", k, str(len(decl["fields"][name])), str(i), kk)
                        )
    return facts


def schema_axiom(e, desc):
    op, k, *args = desc
    arity = int(args[0]) if op == "column" else 1
    r = e.term([f"{k}:R{arity}"], ())
    if op == "some":
        return e.nonempty(r)
    if op == "lone":
        return e.unique(r)
    s = e.term([args[-1] + ":R1"], ())
    if op == "subset":
        return e.subset(r, s)
    x = e.vars(arity)
    if op == "column":
        return z3.ForAll(x, z3.Implies(r.has(x), s.has((x[int(args[1])],))))
    if op == "disjoint":
        return z3.ForAll(x, z3.Not(z3.And(r.has(x), s.has(x))))
    raise ValueError(op)


def verify_pattern(left, right, depth, limit, dependencies, guards, whole_holes=False):
    e = SchemaEncoder(limit, dependencies)
    try:
        l, r = lower(left), lower(right)
        if not whole_holes and (l[0].startswith("?") or r[0].startswith("?")):
            raise Unsupported("whole endpoint is a sorted hole")
        env = [e.single(x) for x in e.vars(depth)]
        a, b = e.term(l, env), e.term(r, env)
        if left[0] != right[0]:
            raise Unsupported("equation sort mismatch")
        if left[0] == "B":
            diff = e.formula(a) != e.formula(b)
        else:
            e.same_arity(a, b)
            v = e.vars(a.arity)
            diff = a.has(v) != b.has(v)
        status, _ = e.query(diff)
        result = dict(
            status={
                "unsat": "unconditionally_valid",
                "sat": "refuted_generalization",
                "unknown": "unresolved",
            }[status],
            unrestricted_query_sha256=sha256(diff.sexpr().encode()).hexdigest(),
        )
        if status == "unsat":
            result["smt2"] = e.obligation(diff)
        if status != "unsat" and guards:
            ax = {desc: schema_axiom(e, desc) for desc in sorted(guards)}
            if e.query(diff, list(ax.values()))[0] == "unsat":
                keep = list(ax)
                for g in list(keep):
                    if e.query(diff, [ax[k] for k in keep if k != g])[0] == "unsat":
                        keep.remove(g)
                result.update(
                    status="declaration_guarded_valid",
                    guards=keep,
                    smt2=e.obligation(diff, [ax[k] for k in keep]),
                    guarded_query_sha256=sha256(
                        z3.And(diff, *[ax[k] for k in keep]).sexpr().encode()
                    ).hexdigest(),
                )
        return result
    except Unsupported as ex:
        return dict(status="unsupported_pattern", reason=str(ex))


def match(pattern, term, bind):
    tag, *args = pattern
    if tag.startswith("?"):
        if tag not in bind:
            bind[tag] = term
        return bind[tag] == term
    return (
        tag == term[0]
        and len(args) == len(term) - 1
        and all(match(x, y, bind) for x, y in zip(args, term[1:]))
    )


def matches(p, a, b, depth):
    if depth != p["outside_binders"]:
        return False
    bindings = {}
    return match(p["left"], a, bindings) and match(p["right"], b, bindings)


def support(ids, cases):
    rr = [cases[i] for i in ids]
    return dict(
        pairs=len(rr),
        inputs=len({r["input_key"] for r in rr}),
        human_parents=len({r["human_parent"] for r in rr}),
        human_neural_pairs=sum(r["human_neural_off_menu"] for r in rr),
    )


def cluster(cases, request, limit):
    rows = {r["pair_id"]: r for r in cases}
    cores = {k: core(r) for k, r in rows.items()}
    # At each radius, group local endpoint shapes. Pair orientation is always original -> candidate.
    regions = defaultdict(set)
    for k, (a, b, _, depth) in cores.items():
        for radius in range(4):
            shape = compact([depth, skeleton(a, radius), skeleton(b, radius)])
            regions[shape].add(k)
    groups = {
        tuple(sorted(v))
        for v in regions.values()
        if len({rows[i]["human_parent"] for i in v}) >= 2
    }
    # An LGG of a broad bucket can erase shared dependencies. Also fit every pair
    # from independent human parents in each coarsest shape before checking its broader support.
    by_roots = defaultdict(list)
    for i, (a, b, _, d) in cores.items():
        by_roots[compact([d, skeleton(a, 0), skeleton(b, 0)])].append(i)
    for member_ids in by_roots.values():
        groups.update(
            tuple(sorted((a, b)))
            for a, b in combinations(member_ids, 2)
            if rows[a]["human_parent"] != rows[b]["human_parent"]
        )
    groups = sorted(groups, key=lambda g: (-len(g), g))
    proposals = {}
    rejected = defaultdict(int)
    for members in groups:
        depth = cores[members[0]][3]
        equations = [
            {"id": i, "left": cores[i][0], "right": cores[i][1]} for i in members
        ]
        value = request(id=members[0], equations=equations)
        if value["status"] != "generalized":
            rejected[value["reason"]] += 1
            continue
        l, r = value["left"], value["right"]
        pattern_id = fingerprint([depth, l, r])
        if pattern_id in proposals:
            continue
        uses = []
        dep = defaultdict(set)
        common = None
        for k, (a, b, _, d) in cores.items():
            bindings = {}
            if depth != d or not (match(l, a, bindings) and match(r, b, bindings)):
                continue
            uses.append(k)
            for h, term in bindings.items():
                if (
                    term[0] in TYPES
                    or term[0].startswith("R")
                    and term[0][1:].isdigit()
                ):
                    slots = free_slots(term)
                else:
                    slots = free_slots(["term", term])
                dep[h].update(slots)
            facts = declared_guards(bindings, names_and_constraints(rows[k]["context"]))
            common = facts if common is None else common & facts
        dep = {h: sorted(v) for h, v in dep.items()}
        if not set(members) <= set(uses):
            raise ValueError("Membership mismatch between Java and Python")
        proposals[pattern_id] = dict(
            id=pattern_id,
            left=l,
            right=r,
            outside_binders=depth,
            match_ids=sorted(uses),
            support=support(uses, rows),
            fitted_count=len(members),
            witnesses=value["witnesses"],
            proposal_digest=value["digest"],
            holes=value["holes"],
            hole_free_debruijn_slots=dep,
            proof=verify_pattern(l, r, depth, limit, dep, common),
        )
    valid = {
        k: p
        for k, p in proposals.items()
        if p["proof"]["status"] == "unconditionally_valid"
    }
    guarded = {
        k: p
        for k, p in proposals.items()
        if p["proof"]["status"] == "declaration_guarded_valid"
    }
    uncovered = {i for p in valid.values() for i in p["match_ids"]}
    covered = set(uncovered)
    chosen = []
    while uncovered:

        def rank(k):
            p = valid[k]
            new = set(p["match_ids"]) & uncovered
            return (
                -len({rows[i]["human_parent"] for i in new}),
                -len(new),
                len(compact([p["left"], p["right"]])),
                k,
            )

        pick = min(valid, key=rank)
        new = sorted(set(valid[pick]["match_ids"]) & uncovered)
        chosen.append(dict(id=pick, new_ids=new, new_support=support(new, rows)))
        uncovered.difference_update(new)
    for k, row in rows.items():
        a, b, frames, depth = cores[k]
        row["core"] = dict(
            frames=frames,
            source=a[1][0].split(":")[0] if a[1][0].startswith("name:") else a[1][0],
            candidate=b[1][0].split(":")[0] if b[1][0].startswith("name:") else b[1][0],
            outside_binders=depth,
            structural_cluster=fingerprint([depth, skeleton(a, 1), skeleton(b, 1)]),
        )
        row["guarded_local_schemas"] = [
            sid for sid, p in sorted(guarded.items()) if k in p["match_ids"]
        ]
        row["certified_local_schemas"] = [
            sid for sid, p in sorted(valid.items()) if k in p["match_ids"]
        ]
        if (
            row["certified_local_schemas"]
            and row["classification"]["relaxed_alloy"]["mismatch"]
        ):
            raise ValueError(
                "Local schema proof contradicted by whole-formula Alloy counterexample: "
                + k
            )
    return dict(
        candidate_groups=len(groups),
        rejected_regions=dict(rejected),
        proposals=sorted(proposals.values(), key=lambda p: p["id"]),
        greedy_cover=chosen,
        certified_cases=support(covered, rows),
    )
