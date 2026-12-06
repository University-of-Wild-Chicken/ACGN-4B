"""First-order translation of the inspected Alloy fragment over an arbitrary nonempty universe.

Signature symbols are initially arbitrary unary predicates; fields are arbitrary predicates of their declared
arity. Binder domains still range over their expression and each quantified variable denotes one atom.
Integer arithmetic and transitive closure are explicitly outside this translation.
"""

from dataclasses import dataclass
from itertools import combinations, product
import re
import z3


class Unsupported(ValueError):
    pass


def names_and_constraints(context):
    """Accept exactly the signature-declaration grammar independently observed in these inputs."""
    grammar = re.compile(
        r"(?:(one)\s+)?sig\s+([SV]\d+)(?:\s+in\s+([SV]\d+))?\s*\{\s*(?:(F\d+)\s*:\s*(?:(set)\s+)?(S\d+)\s*(?:->\s*(S\d+))?)?\s*\}\s*"
    )
    unary, fields, sub, singles, prim = [], {}, [], [], []
    i = 0
    while i < len(context):
        m = grammar.match(context, i)
        if not m:
            raise Unsupported("unsupported declaration syntax")
        one, name, parent, field, is_set, a, b = m.groups()
        unary.append(name)
        if parent:
            sub.append((name, parent))
        else:
            prim.append(name)
        if one:
            singles.append(name)
        if field:
            if bool(is_set) == bool(b):
                raise Unsupported("unsupported field multiplicity")
            fields[field] = [name, a] + ([b] if b else [])
        i = m.end()
    return dict(
        unary=unary, fields=fields, subset=sub, singleton=singles, primitive=prim
    )


@dataclass
class Relation:
    arity: int
    has: object
    atom_tuple: tuple = None


class Encoder:
    def __init__(self, declarations, rlimit=100000):
        self.decl = declarations
        self.ctx = z3.Context()
        self.atom = z3.DeclareSort("Atom", self.ctx)
        self.bool = z3.BoolSort(self.ctx)
        self.serial = 0
        self.limit = rlimit
        self.true = z3.BoolVal(True, self.ctx)
        self.false = z3.BoolVal(False, self.ctx)
        self.symbols = {}
        for name in declarations["unary"]:
            self.symbols[name] = self.pred(name, 1)
        for field, cols in declarations["fields"].items():
            self.symbols[field] = self.pred(field, len(cols))

    def pred(self, name, arity):
        fun = z3.Function(name, *([self.atom] * arity), self.bool)
        return Relation(arity, lambda xs: fun(*xs))

    def vars(self, n):
        start = self.serial
        self.serial += n
        return tuple(z3.Const(f"a{i}", self.atom) for i in range(start, start + n))

    def single(self, atom):
        return Relation(1, lambda xs: xs[0] == atom, (atom,))

    def rel(self, value):
        if not isinstance(value, Relation):
            raise Unsupported("expected relation")
        return value

    def formula(self, value):
        if not isinstance(value, z3.BoolRef):
            raise Unsupported("expected formula")
        return value

    def same_arity(self, a, b):
        if self.rel(a).arity != self.rel(b).arity:
            raise Unsupported("ambiguous polymorphic relation")

    def subset(self, a, b):
        self.same_arity(a, b)
        if a.atom_tuple is not None:
            return b.has(a.atom_tuple)
        v = self.vars(a.arity)
        return z3.ForAll(v, z3.Implies(a.has(v), b.has(v)))

    def nonempty(self, r):
        self.rel(r)
        if r.atom_tuple is not None:
            return self.true
        v = self.vars(r.arity)
        return z3.Exists(v, r.has(v))

    def unique(self, r):
        self.rel(r)
        if r.atom_tuple is not None:
            return self.true
        a, b = self.vars(r.arity), self.vars(r.arity)
        same = z3.And(*[v == w for v, w in zip(a, b)])
        return z3.ForAll((*a, *b), z3.Implies(z3.And(r.has(a), r.has(b)), same))

    def quantified(self, op, ds, body, env):
        arity = sum(int(d[0].split(":")[1]) for d in ds)

        def satisfying(atoms):
            local, membership = list(env), []
            pos = 0
            for d in ds:
                head = d[0].split(":")
                if head[0] != "decl" or head[2:] != ["false"] * 3 or d[1][0] != "ONEOF":
                    raise Unsupported(
                        "only atomic undistinguished quantifier bindings are encoded"
                    )
                domain = self.rel(self.term(d[1][1], local))
                if domain.arity != 1:
                    raise Unsupported("nonunary binder domain")
                atoms_in_decl = atoms[pos : pos + int(head[1])]
                membership.extend(domain.has((atom,)) for atom in atoms_in_decl)
                local.extend(self.single(atom) for atom in atoms_in_decl)
                pos += len(atoms_in_decl)
            return z3.And(*membership), self.formula(self.term(body, local))

        def where(atoms):
            member, holds = satisfying(atoms)
            return z3.And(member, holds)

        r = Relation(arity, where)
        if op == "COMPREHENSION":
            return r
        if op == "ALL":
            xs = self.vars(arity)
            member, holds = satisfying(xs)
            return z3.ForAll(xs, z3.Implies(member, holds))
        if op == "SOME":
            return self.nonempty(r)
        if op == "NO":
            return z3.Not(self.nonempty(r))
        if op == "LONE":
            return self.unique(r)
        if op == "ONE":
            return z3.And(self.nonempty(r), self.unique(r))
        raise Unsupported("quantifier " + op)

    def term(self, t, env=()):
        tag, *children = t
        if tag.startswith("bound:"):
            index = int(tag.split(":")[1])
            if index > len(env):
                raise Unsupported("binding outside this structural fragment")
            return env[-index]
        if tag.startswith(("sig:this/", "field:this/")):
            return self.symbols[tag.split("/")[-1]]
        if tag == "sig:none":
            return Relation(1, lambda xs: self.false)
        if tag == "sig:univ":
            return Relation(1, lambda xs: self.true)
        if tag == "const:IDEN:0:":
            return Relation(2, lambda xs: xs[0] == xs[1])
        if tag == "TRUE":
            return self.true
        if tag == "FALSE":
            return self.false
        if tag == "let":
            return self.term(children[1], (*env, self.term(children[0], env)))
        if tag.startswith("qt:"):
            return self.quantified(tag[3:], children[:-1], children[-1], env)
        if tag in (
            "CLOSURE",
            "RCLOSURE",
            "CARDINALITY",
            "CAST2SIGINT",
            "GT",
        ) or tag.startswith("const:NUMBER:"):
            raise Unsupported("closure" if "CLOSURE" in tag else "bounded integer")
        vs = [self.term(x, env) for x in children]
        if tag in ("AND", "OR", "IMPLIES", "IFF", "NOT"):
            f = [self.formula(v) for v in vs]
            if tag == "AND":
                return z3.And(*f)
            if tag == "OR":
                return z3.Or(*f)
            if tag == "IMPLIES":
                return z3.Implies(*f)
            if tag == "IFF":
                return f[0] == f[1]
            return z3.Not(f[0])
        if tag in ("NO", "SOME", "ONE", "LONE"):
            (r,) = vs
            if tag == "NO":
                return z3.Not(self.nonempty(r))
            if tag == "SOME":
                return self.nonempty(r)
            if tag == "LONE":
                return self.unique(r)
            return z3.And(self.nonempty(r), self.unique(r))
        if tag in ("IN", "NOT_IN", "EQUALS", "NOT_EQUALS"):
            a, b = vs
            if tag in ("IN", "NOT_IN"):
                x = self.subset(a, b)
                return x if tag == "IN" else z3.Not(x)
            self.same_arity(a, b)
            if a.atom_tuple is not None and b.atom_tuple is not None:
                x = z3.And(*[v == w for v, w in zip(a.atom_tuple, b.atom_tuple)])
            else:
                v = self.vars(a.arity)
                x = z3.ForAll(v, a.has(v) == b.has(v))
            return x if tag == "EQUALS" else z3.Not(x)
        if tag in ("MINUS", "PLUS", "INTERSECT"):
            a, b = vs
            self.same_arity(a, b)
            if tag == "MINUS":
                return Relation(
                    a.arity, lambda xs: z3.And(a.has(xs), z3.Not(b.has(xs)))
                )
            comb = z3.Or if tag == "PLUS" else z3.And
            return Relation(a.arity, lambda xs: comb(a.has(xs), b.has(xs)))
        if tag == "ARROW":
            a, b = map(self.rel, vs)
            atoms = (
                None
                if a.atom_tuple is None or b.atom_tuple is None
                else a.atom_tuple + b.atom_tuple
            )
            return Relation(
                a.arity + b.arity,
                lambda xs: z3.And(a.has(xs[: a.arity]), b.has(xs[a.arity :])),
                atoms,
            )
        if tag == "JOIN":
            a, b = map(self.rel, vs)

            def join(xs):
                if a.arity == 1 and a.atom_tuple is not None:
                    return b.has(a.atom_tuple + xs)
                if b.arity == 1 and b.atom_tuple is not None:
                    return a.has(xs + b.atom_tuple)
                mid = self.vars(1)
                return z3.Exists(
                    mid,
                    z3.And(
                        a.has(xs[: a.arity - 1] + mid), b.has(mid + xs[a.arity - 1 :])
                    ),
                )

            return Relation(a.arity + b.arity - 2, join)
        if tag == "DOMAIN":
            a, b = map(self.rel, vs)
            if a.arity != 1:
                raise Unsupported("nonunary domain")
            return Relation(b.arity, lambda xs: z3.And(a.has(xs[:1]), b.has(xs)))
        raise Unsupported("operator " + tag)

    def axioms(self):
        d, syms = self.decl, self.symbols
        ax = {}
        for child, parent in d["subset"]:
            ax["subset." + child] = self.subset(syms[child], syms[parent])
        for a, b in combinations(d["primitive"], 2):
            x = self.vars(1)
            ax["disjoint." + a + "." + b] = z3.ForAll(
                x, z3.Not(z3.And(syms[a].has(x), syms[b].has(x)))
            )
        for field, cols in d["fields"].items():
            x = self.vars(len(cols))
            for i, name in enumerate(cols):
                ax[f"field.{field}.{i}"] = z3.ForAll(
                    x, z3.Implies(syms[field].has(x), syms[name].has((x[i],)))
                )
        for name in d["singleton"]:
            ax["nonempty." + name] = self.nonempty(syms[name])
            ax["lone." + name] = self.unique(syms[name])
        return ax

    def witness(self, model):
        universe = model.get_universe(self.atom) or [
            model.eval(self.vars(1)[0], model_completion=True)
        ]
        if len(universe) > 10:
            return None
        universe = sorted(universe, key=str)
        rels = {}
        for name, r in self.symbols.items():
            rels[name] = [
                list(idx)
                for idx in product(range(len(universe)), repeat=r.arity)
                if z3.is_true(
                    model.eval(
                        r.has(tuple(universe[i] for i in idx)), model_completion=True
                    )
                )
            ]
        return dict(atoms=len(universe), relations=rels)

    def obligation(self, f, ax=()):
        solver = z3.Solver(ctx=self.ctx)
        solver.add(f, *ax)
        return solver.sexpr() + "\n(check-sat)\n"

    def query(self, f, ax=None, get_model=False):
        solver = z3.Solver(ctx=self.ctx)
        solver.set(rlimit=self.limit, random_seed=0)
        solver.add(f)
        if ax:
            solver.add(*ax)
        status = solver.check()
        if status == z3.unsat:
            return "unsat", None
        if status == z3.unknown:
            return "unknown", None
        return "sat", self.witness(solver.model()) if get_model else None


def map_scoped(t, level, f):
    """Traverse de Bruijn scopes, including sequential Alloy quantifier declarations and let values."""
    head, *args = t
    if head.startswith("qt:"):
        new = []
        for d in args[:-1]:
            new.append([d[0], f(d[1], level)])
            level += int(d[0].split(":")[1])
        return [head, *new, f(args[-1], level)]
    if head == "let":
        return [head, f(args[0], level), f(args[1], level + 1)]
    return [head, *[f(x, level) for x in args]]


def shift(t, count, level=0):
    if t[0].startswith("bound:"):
        i = int(t[0][6:])
        return [f"bound:{i+count}"] if i > level else t
    return map_scoped(t, level, lambda c, d: shift(c, count, d))


def subst(t, value, level=0):
    if t[0].startswith("bound:"):
        i = int(t[0][6:])
        if i == level + 1:
            return shift(value, level)
        return [f"bound:{i-1}"] if i > level + 1 else t
    return map_scoped(t, level, lambda c, d: subst(c, value, d))


def inline_lets(t):
    if t[0] == "let":
        return inline_lets(subst(t[2], inline_lets(t[1])))
    return [t[0], *[inline_lets(c) for c in t[1:]]]


def escaping_indices(t):
    result = set()

    def visit(n, level):
        if n[0].startswith("bound:"):
            distance = int(n[0][6:]) - level
            if distance > 0:
                result.add(distance)
            return n
        return map_scoped(n, level, visit)

    visit(t, 0)
    return sorted(result)


class AbstractEncoder(Encoder):
    """Sound overapproximation: share identical opaque Boolean tests with explicit lexical arguments."""

    def __init__(self, d, limit):
        super().__init__(d, limit)
        self.opaque = {}

    def term(self, t, env=()):
        from hashlib import sha256
        import json

        tag = t[0]
        try:
            return super().term(t, env)
        except Unsupported:
            # Abstract only a complete Boolean test. Retain quantification and connective meaning
            # where their children can be encoded. An invalid arbitrarily chosen opaque test can
            # refute this *abstraction*, so only UNSAT is an unrestricted certificate.
            boolean = {
                "EQUALS",
                "NOT_EQUALS",
                "IN",
                "NOT_IN",
                "NO",
                "SOME",
                "LONE",
                "ONE",
                "GT",
            }
            if tag not in boolean and tag not in {
                "qt:" + q for q in ("SOME", "NO", "ALL", "ONE", "LONE")
            }:
                raise
            args = escaping_indices(t)
            if any(
                i > len(env)
                or env[-i].atom_tuple is None
                or len(env[-i].atom_tuple) != 1
                for i in args
            ):
                raise
            key = sha256(json.dumps(t, separators=(",", ":")).encode()).hexdigest()
            if key not in self.opaque:
                self.opaque[key] = z3.Function(
                    "opaque_" + key, *([self.atom] * len(args)), self.bool
                )
            return self.opaque[key](*(env[-i].atom_tuple[0] for i in args))
