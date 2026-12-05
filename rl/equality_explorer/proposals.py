"""A finite source-only neighborhood for constrained equality exploration.

Every proposal, including changes of multiplicity or polarity, still needs a
fresh verifier decision. The same neighborhood is available to a uniform policy.
"""
from hashlib import sha256

from .vocab import lex


def _sites(tokens):
    """Visit the whole expression and nested parenthesized argument spans."""
    yield 0, len(tokens)
    stack = []
    for i, token in enumerate(tokens):
        if token == "(":
            stack.append(i)
        elif token == ")" and stack:
            start = stack.pop()
            yield start + 1, i


def _surface(tokens):
    depth = 0
    for i, token in enumerate(tokens):
        if token in {")", "]", "}"}:
            depth -= 1
        if depth == 0:
            yield i, token
        if token in {"(", "[", "{"}:
            depth += 1


def _edits(tokens):
    if len(tokens) < 2:
        return
    top = list(_surface(tokens))
    first, rest = tokens[0], " ".join(tokens[1:])
    quantifiers = ("all", "some", "no", "one", "lone")
    bar = next((i for i, token in top if token == "|"), None)
    if first in quantifiers and bar is not None:
        decl = " ".join(tokens[1:bar])
        body = " ".join(tokens[bar + 1:])
        if first in {"all", "some", "no"}:
            dual = {"all": "no", "some": "all", "no": "all"}[first]
            inner = f"{dual} {decl} | not ( {body} )"
            yield f"not ( {inner} )" if first == "some" else inner
        if first == "one":
            yield f"( some {decl} | {body} ) and ( lone {decl} | {body} )"
        if first == "lone":
            yield f"( no {decl} | {body} ) or ( one {decl} | {body} )"
        for alternate in quantifiers:
            if alternate != first:
                yield f"{alternate} {rest}"
        return

    for operators in (("iff", "<=>"), ("implies", "=>"), ("or", "||"), ("and", "&&"),
                      ("in", "=")):
        split = next(((i, token) for i, token in top if i > 0 and token in operators), None)
        if split is None:
            continue
        i, op = split
        negated = tokens[i - 1] in {"!", "not"}
        left = " ".join(tokens[:i - int(negated)])
        right = " ".join(tokens[i + 1:])
        if not left or not right:
            return
        a, b = f"( {left} )", f"( {right} )"
        if op == "in":
            yield f"{'some' if negated else 'no'} ( {a} - {b} )"
            yield f"{'no' if negated else 'some'} ( {a} - {b} )"
            yield f"{b} in {a}"
            yield f"{a} = {b}"
        elif op == "=":
            inclusion = f"( {a} in {b} ) and ( {b} in {a} )"
            yield f"not ( {inclusion} )" if negated else inclusion
            yield f"{a} in {b}"
            yield f"{a} not in {b}"
        elif op in {"and", "&&", "or", "||"}:
            dual = "or" if op in {"and", "&&"} else "and"
            yield f"not ( not {a} {dual} not {b} )"
            yield f"{a} {dual} {b}"
            yield f"{b} {op} {a}"
            yield f"{a} implies {b}"
        elif op in {"implies", "=>"}:
            yield f"not {a} or {b}"
            yield f"not {b} implies not {a}"
            yield f"{b} implies {a}"
            yield f"{a} and {b}"
        else:
            yield f"( {a} implies {b} ) and ( {b} implies {a} )"
            yield f"{a} implies {b}"
            yield f"{a} or {b}"
        return

    if first in {"some", "no", "one", "lone"}:
        # These formulas apply to arbitrary-arity expressions. Equality to
        # 'none' alone would need the operand's arity in some contexts.
        if first in {"no", "some"}:
            dual = "some" if first == "no" else "no"
            yield f"not ( {dual} {rest} )"
        elif first == "one":
            yield f"( some {rest} ) and ( lone {rest} )"
        else:
            yield f"( no {rest} ) or ( one {rest} )"
        for alternate in ("no", "some", "one", "lone"):
            if alternate != first:
                yield f"{alternate} {rest}"


def proposal_candidates(source, limit=10):
    """Generate possible single-site edits, with stable, unlabeled option order."""
    if limit <= 0:
        raise ValueError("candidate limit must be positive")
    tokens = list(lex(source))
    original = " ".join(tokens)
    seen = {original}
    sites = []
    for start, end in _sites(tokens):
        options = []
        for edit in _edits(tokens[start:end]):
            candidate = " ".join([*tokens[:start], edit, *tokens[end:]])
            if candidate not in seen:
                options.append(candidate)
                seen.add(candidate)
        if options:
            sites.append(options)
    # Interleave edit sites so nested rewrites stay reachable in long inputs.
    selected = [options[i] for i in range(max(map(len, sites), default=0))
                for options in sites if i < len(options)][:limit]
    return sorted(selected, key=lambda s: sha256((original + "\n" + s).encode()).digest())
