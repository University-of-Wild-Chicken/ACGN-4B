"""Fail-closed law quality for already native-verified masked Alloy pairs.

The caller is responsible for checking native equivalence, CanDis novelty, teacher
exclusion and larger scopes. This module is a second, independent logical filter.
It never loads a search bank, a model, or a held-out predicate.
"""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import tempfile

import z3

ROOT = Path(__file__).resolve().parents[1]
MINER = ROOT / "scripts/escape_families"
# Historical miner modules use sibling imports. Keep the sealed v3.6 code intact.
sys.path[:0] = [str(ROOT), str(MINER)]
from classify import guard_check
from logic import AbstractEncoder, Relation, Unsupported, escaping_indices, inline_lets
from rl.equality_explorer.verifier_build import verify_build

LIMIT = 100000
BUILD = ROOT / "build/v3.7"
RELEASE = ROOT / ".deps/acgn-v3.7"
CLASSES = BUILD / "verifier/classes"


@contextmanager
def terms_worker():
    """CPU-only sibling of v37_audit_native.term_worker (no Torch import)."""
    build = verify_build(CLASSES, BUILD / "normalizer", RELEASE)
    if build["build"]["acgn"]["tag"] != "v3.7":
        raise ValueError("Expected CanDis v3.7")
    with tempfile.TemporaryDirectory() as scratch:
        cp = os.pathsep.join((str(CLASSES), str(RELEASE / "lib/*")))
        subprocess.run(
            [
                "javac",
                "--release",
                "17",
                "-encoding",
                "UTF-8",
                "-proc:none",
                "-cp",
                cp,
                "-d",
                scratch,
                str(MINER / "EscapeTerms.java"),
            ],
            check=True,
            # The runtime SAT4J instrumentation targets solver JVMs only.
            env={k: v for k, v in os.environ.items() if k != "JAVA_TOOL_OPTIONS"},
        )
        with subprocess.Popen(
            [
                "java",
                "-Xmx768m",
                "-XX:ActiveProcessorCount=2",
                "-Dorg.slf4j.simpleLogger.defaultLogLevel=error",
                "-cp",
                scratch + os.pathsep + cp,
                "explorer.EscapeTerms",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:

            def request(**item):
                proc.stdin.write(json.dumps(item) + "\n")
                proc.stdin.flush()
                if not select.select([proc.stdout], [], [], 60)[0]:
                    raise TimeoutError(
                        "EscapeTerms failed to reply for " + str(item["id"])
                    )
                result = json.loads(proc.stdout.readline())
                if result.pop("id") != item["id"]:
                    raise RuntimeError("Out-of-order AST reply")
                return result

            try:
                yield request
            finally:
                proc.kill()


_SIG = re.compile(
    r"(?:(abstract|one|some|lone)\s+)?sig\s+([SV]\d+(?:\s*,\s*[SV]\d+)*)"
    r"(?:\s+(in|extends)\s+([SV]\d+))?\s*\{([^{}]*)\}\s*"
)
_FIELD = re.compile(
    r"(F\d+)\s*:\s*(?:(set|lone|some|one)\s+)?(S\d+)(?:\s*->\s*(S\d+))?"
)


def declarations(context):
    """Also handle grouped names, multiple fields and extends in training contexts.

    Keep only necessary conditions on models. Dropping abstract exhaustiveness,
    sibling separation and per-row field multiplicities is a sound weakening.
    """
    d = dict(unary=[], fields={}, subset=[], singleton=[], primitive=[])
    text = context.strip()
    pos = 0
    while pos < len(text):
        m = _SIG.match(text, pos)
        if not m:
            raise Unsupported("unsupported declaration syntax")
        mod, names, _, parent, body = m.groups()
        names = re.split(r"\s*,\s*", names)
        for name in names:
            if name in d["unary"]:
                raise Unsupported("duplicate signature")
            d["unary"].append(name)
            if mod == "one":
                d["singleton"].append(name)
            if parent:
                d["subset"].append((name, parent))
            else:
                d["primitive"].append(name)
        if body.strip():
            if len(names) != 1:
                raise Unsupported("grouped field owners")
            for field in body.split(","):
                f = _FIELD.fullmatch(field.strip())
                if not f:
                    raise Unsupported("unsupported field type")
                symbol, _, a, b = f.groups()
                if symbol in d["fields"]:
                    raise Unsupported("overloaded field")
                d["fields"][symbol] = names + [a] + ([b] if b else [])
        pos = m.end()
    return d


def digest(data):
    return sha256(
        json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


class LawEncoder(AbstractEncoder):
    """Share identical closure applications as arbitrary binary relations."""

    def axioms(self):
        ax = super().axioms()
        # Every nonempty path begins and ends in the corresponding columns.
        # This holds for ^F but not *F (which also contains the whole identity).
        for name, cols in self.decl["fields"].items():
            key = "closure_" + digest(["CLOSURE", [f"field:this/{cols[0]}/{name}"]])
            if key not in self.opaque or len(cols) != 2:
                continue
            x = self.vars(2)
            for i, col in enumerate(cols):
                slot = f"field.{name}.{i}"
                ax[slot] = z3.And(
                    ax[slot],
                    z3.ForAll(
                        x,
                        z3.Implies(
                            self.opaque[key](*x), self.symbols[col].has((x[i],))
                        ),
                    ),
                )
        return ax

    def term(self, t, env=()):
        op = t[0]
        if op in ("CLOSURE", "RCLOSURE"):
            args = escaping_indices(t)
            if any(
                i > len(env) or not env[-i].atom_tuple or len(env[-i].atom_tuple) != 1
                for i in args
            ):
                raise Unsupported("non-atomic dependency in closure")
            key = "closure_" + digest(t)
            if key not in self.opaque:
                self.opaque[key] = z3.Function(
                    key, *([self.atom] * (len(args) + 2)), self.bool
                )
            free = tuple(env[-i].atom_tuple[0] for i in args)
            return Relation(2, lambda xs: self.opaque[key](*(free + tuple(xs))))
        if op == "RANGE":
            a, b = (self.rel(self.term(c, env)) for c in t[1:])
            if b.arity != 1:
                raise Unsupported("non-unary range")
            return Relation(a.arity, lambda xs: z3.And(a.has(xs), b.has(xs[-1:])))
        if op == "TRANSPOSE":
            a = self.rel(self.term(t[1], env))
            if a.arity != 2:
                raise Unsupported("nonbinary transpose")
            return Relation(2, lambda xs: a.has(xs[::-1]))
        if op in ("IN", "NOT_IN") and t[2][0] in ("LONEOF", "SOMEOF", "ONEOF"):
            a, b = (self.rel(self.term(c, env)) for c in (t[1], t[2][1]))
            tests = [self.subset(a, b)]
            if t[2][0] != "LONEOF":
                tests.append(self.nonempty(a))
            if t[2][0] != "SOMEOF":
                tests.append(self.unique(a))
            result = z3.And(*tests)
            return z3.Not(result) if op == "NOT_IN" else result
        return super().term(t, env)


def edit_family(trees, d):
    """Group syntactically identical edits up to common frames and symbol names."""
    a, b = trees
    while a[0] == b[0] and len(a) == len(b):
        diff = [i for i in range(1, len(a)) if a[i] != b[i]]
        if len(diff) != 1 or (a[0].startswith("qt:") and diff[0] != len(a) - 1):
            break
        a, b = a[diff[0]], b[diff[0]]
    names = {}

    def abstract(t):
        tag = t[0]
        if tag.startswith(("sig:this/", "field:this/")):
            arity = len(d["fields"].get(tag.split("/")[-1], [None]))
            tag = names.setdefault(tag, f"R{arity}_{len(names)}")
        return [tag, *(abstract(c) for c in t[1:])]

    return digest([abstract(a), abstract(b)])


def artifacts(tree, d, e, axioms):
    """Find neutral Boolean operands and unused or singleton quantifier slots.

    All indices refer to the resolved AST, after capture-avoiding let expansion.
    A later declaration's range counts as a use of each earlier variable.
    Test each neutral operand independently of its siblings. Free lexical
    variables denote arbitrary atoms, with no assumptions from the enclosing test.
    """
    findings = []

    def visit(t, path, depth):
        tag = t[0]
        if tag.startswith("qt:"):
            widths = [int(c[0].split(":")[1]) for c in t[1:-1]]
            used = set(escaping_indices(t[-1]))
            slots = sum(widths)
            for i, w in reversed(list(enumerate(widths, 1))):
                spec, domain = t[i]
                if spec.split(":")[2:] != ["false"] * 3 or domain[0] != "ONEOF":
                    raise Unsupported("non-atomic or distinguished binder")
                dom = domain[1]
                singleton = dom[0].startswith("bound:") or (
                    dom[0].startswith("sig:this/") and dom[0][9:] in d["singleton"]
                )
                for j in range(w):
                    unused = w - j not in used
                    if tag != "qt:COMPREHENSION" and (unused or singleton):
                        findings.append(
                            dict(
                                kind="vacuous_or_singleton_binder",
                                path=path + [i],
                                slot=j,
                                quantifier=tag,
                                domain=dom,
                                unused=unused,
                                singleton=singleton,
                            )
                        )
                used = {j - w for j in used if j > w} | set(escaping_indices(dom))
                slots -= w
                visit(dom, path + [i, 1, 1], depth + slots)
            visit(t[-1], path + [len(t) - 1], depth + sum(widths))
            return
        # Alloy x in lone R expands to x in R and lone x. Inspect the
        # implicit conjunct as well as surface-level Boolean connectives.
        if tag in ("IN", "NOT_IN") and t[2][0] in ("SOMEOF", "LONEOF", "ONEOF"):
            env = [e.single(x) for x in e.vars(depth)]
            operand = [t[2][0][:-2], t[1]]
            violation = z3.Not(e.formula(e.term(operand, env)))
            if e.query(violation, axioms)[0] == "unsat":
                findings.append(
                    dict(
                        kind="declaration_tautology_splice",
                        connective=tag,
                        path=path + [2],
                        constant_value=True,
                        operand=operand,
                        implicit=True,
                        smt2=e.obligation(violation, axioms),
                    )
                )
        for i, child in enumerate(t[1:], 1):
            if tag in {"AND", "IFF", "OR", "IMPLIES"}:
                env = [e.single(x) for x in e.vars(depth)]
                test = e.formula(e.term(child, env))
                # A false IFF operand or consequent adds only a negation.
                values = {
                    "IFF": [True, False],
                    "AND": [True],
                    "OR": [False],
                    "IMPLIES": [i == 1],
                }[tag]
                for value in values:
                    violation = z3.Not(test) if value else test
                    if e.query(violation, axioms)[0] != "unsat":
                        continue
                    findings.append(
                        dict(
                            kind="declaration_tautology_splice",
                            connective=tag,
                            path=path + [i],
                            constant_value=value,
                            operand=child,
                            smt2=e.obligation(violation, axioms),
                        )
                    )
            visit(child, path + [i], depth)

    visit(tree, [], 0)
    return findings


def added_artifacts(trees, d, e, axioms):
    """Ignore unchanged artifacts inherited from the source, one occurrence at a time."""

    def key(item):
        return digest(
            {k: v for k, v in item.items() if k not in ("path", "slot", "smt2")}
        )

    old, new = [artifacts(t, d, e, axioms) for t in trees]
    remaining = Counter(map(key, old))
    added = []
    for item in new:
        k = key(item)
        if remaining[k]:
            remaining[k] -= 1
        else:
            added.append(item)
    return added


def nested_guard(e, trees, p, q, ax):
    """Eliminate a newly inserted multiplicity guard in its lexical context.

    Unlike an unrestricted tautology, a guard can follow from the enclosing
    quantifier or an antecedent. Require equivalence of both original endpoints
    to the entire residual after replacing one guard by a Boolean constant.
    """

    def positions(t, path=(), framed=False):
        tag = t[0]
        if (
            framed
            and tag in {"SOME", "NO", "ONE", "LONE"}
            and t[1][0].startswith(("sig:this/", "field:this/", "bound:"))
        ):
            yield path, t
        for i, child in enumerate(t[1:], 1):
            yield from positions(
                child, path + (i,), framed or tag in {"AND", "OR", "IFF", "IMPLIES"}
            )

    def replace(t, path, constant):
        if not path:
            return [constant]
        i = path[0]
        return [*t[:i], replace(t[i], path[1:], constant), *t[i + 1 :]]

    old = Counter(digest(g) for _, g in positions(trees[0]))
    for path, guard in positions(trees[1]):
        k = digest(guard)
        if old[k]:
            old[k] -= 1
            continue
        for constant in ("TRUE", "FALSE"):
            survivor = replace(trees[1], path, constant)
            target = e.formula(e.term(survivor))
            if (
                e.query(q != target, ax)[0] == "unsat"
                and e.query(p != target, ax)[0] == "unsat"
            ):
                return dict(
                    status="nested guard eliminated",
                    path=list(path),
                    guard=guard,
                    survivor=survivor,
                    smt2=[e.obligation(f != target, ax) for f in (p, q)],
                )
    return None


def certify(context, source_tree, candidate_tree, limit=LIMIT):
    """Proof and artifact receipts. UNKNOWN never proves a conclusion or minimality."""
    v = dict(
        nontrivial=False,
        unconditional=False,
        trivial=False,
        proved=False,
        flags=[],
        category="unresolved",
        sufficient_constraints=[],
        minimality_verified=False,
        family_id=None,
    )
    try:
        d = declarations(context)
        trees = [inline_lets(x) for x in (source_tree, candidate_tree)]
        v["family_id"] = edit_family(trees, d)
        e = LawEncoder(d, limit)
        p, q = [e.formula(e.term(t)) for t in trees]
        diff = p != q
        v["unrestricted"] = e.query(diff)[0]
        ax = e.axioms()
        all_ax = list(ax.values())
        keep = []
        if v["unrestricted"] == "unsat":
            v.update(
                unconditional=True,
                category="unconditional",
                proved=True,
                minimality_verified=True,
            )
        else:
            v["declared"] = e.query(diff, all_ax)[0]
            if v["declared"] == "unsat":
                keep = list(ax)
                for k in tuple(keep):
                    if e.query(diff, [ax[j] for j in keep if j != k])[0] == "unsat":
                        keep.remove(k)
                deletion = {}
                for k in keep:
                    smaller = [ax[j] for j in keep if j != k]
                    deletion[k] = e.query(diff, smaller)[0]
                v.update(
                    proved=True,
                    unconditional=not keep,
                    category="declaration_guarded" if keep else "unconditional",
                    sufficient_constraints=keep,
                    deletion_checks=deletion,
                    minimality_verified=all(s == "sat" for s in deletion.values()),
                )
        if v["proved"]:
            v["smt2"] = e.obligation(diff, [ax[k] for k in keep])
        added = added_artifacts(trees, d, e, all_ax)
        guard = guard_check(e, trees, [p, q], all_ax)
        if not added and not guard and v["proved"]:
            guard = nested_guard(e, trees, p, q, all_ax)
        flags = {item["kind"] for item in added}
        if guard:
            flags.add("vacuous_guard")
        if trees[0] == trees[1]:
            flags.add("identical_after_let_expansion")
        v.update(
            flags=sorted(flags),
            trivial=bool(flags),
            nontrivial=v["proved"] and not flags,
            artifacts=added,
            guard=guard,
            opaque_tests=sorted(e.opaque),
        )
    except Unsupported as ex:
        v.update(
            proved=False,
            nontrivial=False,
            unconditional=False,
            category="unsupported",
            minimality_verified=False,
            reason=str(ex),
        )
    return v


def concise(item):
    if isinstance(item, dict):
        return {k: concise(v) for k, v in item.items() if k != "smt2"}
    if isinstance(item, list):
        return [concise(x) for x in item]
    return item


class LawQuality:
    """Context-managed classifier for accepted, normalized candidates only."""

    def __init__(self, limit=LIMIT):
        self.limit = limit

    def __enter__(self):
        self._worker = terms_worker()
        self._request = self._worker.__enter__()
        return self

    def __exit__(self, *exc):
        return self._worker.__exit__(*exc)

    def assess(self, context, source, candidate):
        r = self._request(
            id="quality", context=context, source=source, candidate=candidate
        )
        return concise(
            certify(context, r["source"]["tree"], r["candidate"]["tree"], self.limit)
        )
