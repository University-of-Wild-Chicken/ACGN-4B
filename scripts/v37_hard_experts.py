"""Train-only CPU expert iteration for hard v3.7 Alloy predicates.

No model weights, mined laws, or held-out examples enter proposal generation.
Use fixed random orders over source-level identities, then grow verified pivots.
"""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from audit_pivot32 import (
    ROOT,
    decision,
    eligible_at_three,
    equivalent,
    file_hash,
    indexed,
    outside,
    read,
    require,
    rows,
    write,
)
from rl.equality_explorer.proposals import _sites, _surface, proposal_candidates
from rl.equality_explorer.vocab import lex

OUT = ROOT / "evidence/v3.7/hard-experts"
BASE = ROOT / "build/v3.7-next/base"
SEEDS = (18731, 18732, 18733)
BUDGET = 6
MAX_TARGETS = 4
SHARDS = 24
LIMIT = 96
FIELDS = (
    "id",
    "group",
    "family",
    "source",
    "context",
    "input_key",
    "origin",
    "source_norm",
    "teacher_keys",
    "split",
)


def identities(tokens, fresh):
    """Elementary propositional, set, quantifier and finite-cardinality identities.

    Surface sites need not be well typed. All candidates face the original native
    verifier and the same unbounded quality gate before becoming search pivots.
    """
    if len(tokens) < 2:
        return
    top = list(_surface(tokens))
    first = tokens[0]
    mult = {"some", "no", "one", "lone"}
    bar = next((i for i, t in top if t == "|"), None)
    if bar and first in mult | {"all"}:
        decl, body = " ".join(tokens[1:bar]), " ".join(tokens[bar + 1 :])
        if first == "all":
            yield "comprehension", f"no {{ {decl} | not ({body}) }}"
        else:
            yield "comprehension", f"{first} {{ {decl} | {body} }}"
        if ":" in tokens and "," not in tokens[1:bar] and tokens.index(":") == 2:
            x = tokens[1]
            domain = " ".join(tokens[3:bar])
            witness = f"{{ {x} : {domain} | {body} }}"
            if first == "all":
                yield "filter-domain", f"({witness} = ({domain}))"
                yield "filter-cover", f"(({domain}) in {witness})"
            if first in mult and "," not in tokens[1:bar]:
                yield "filter-product", f"{first} ({witness} -> {witness})"
        return

    for ops in (("iff", "<=>"), ("implies", "=>"), ("or", "||"), ("and", "&&"), ("in", "=")):
        split = next(((i, t) for i, t in top if i and t in ops), None)
        if not split:
            continue
        i, op = split
        neg = tokens[i - 1] in ("!", "not")
        if i <= int(neg) or i + 1 == len(tokens):
            return
        a, b = "(" + " ".join(tokens[: i - int(neg)]) + ")", "(" + " ".join(tokens[i + 1 :]) + ")"
        if op in ("in", "="):

            def sign(s):
                return "not (" + s + ")" if neg else s

            if op == "in":
                yield "meet-order", sign(f"({a} & {b}) = {a}")
                yield "join-order", sign(f"({a} + {b}) = {b}")
                yield "order-by-union", sign(f"no (({a} + {b}) - {b})")
                yield "order-by-meet", sign(f"no ({a} - ({a} & {b}))")
                yield "pointwise-order", sign(f"all {fresh}: {a} | {fresh} in {b}")
                yield "pointwise-meet", sign(f"all {fresh}: {a} | some ({fresh} & {b})")
            else:
                yield "symmetric-difference", sign(f"no (({a} - {b}) + ({b} - {a}))")
                yield "meet-join", sign(f"({a} + {b}) in ({a} & {b})")
                yield "equal-remainders", sign(f"({a} - {b}) = ({b} - {a})")
                yield "union-intersection", sign(f"({a} + {b}) = ({a} & {b})")
        elif op in ("iff", "<=>"):
            yield "boolean-split", f"(({a} and {b}) or (not {a} and not {b}))"
            yield "boolean-consensus", f"(({a} or not {b}) and ({b} or not {a}))"
            yield "boolean-order", f"(({a} or {b}) implies ({a} and {b}))"
        elif op in ("=>", "implies"):
            yield "denied-witness", f"not ({a} and not {b})"
            yield "boolean-consensus", f"({b} or (not {a} and not {b}))"
            yield "boolean-order", f"(({a} or {b}) iff {b})"
        elif op in ("or", "||"):
            yield "disjunction-split", f"({a} or (not {a} and {b}))"
            yield "disjunction-conditional", f"(not {a} implies {b})"
            yield "disjunction-iff", f"(not {a} iff ({b} and not {a}))"
        else:
            yield "conjunction-conditional", f"not ({a} implies not {b})"
            yield "conjunction-not", f"not (not {a} or not {b})"
            yield "conjunction-iff", f"({a} and ({a} iff {b}))"
        return

    if first in mult:
        rel = "(" + " ".join(tokens[1:]) + ")"
        # The product preserves the trichotomy empty/singleton/at least two.
        if "->" not in tokens and not any(s.startswith("F") for s in tokens):
            yield "product-multiplicity", f"{first} ({rel} -> {rel})"
        if first in ("no", "some"):
            op = "=" if first == "no" else "!="
            yield "empty-difference", f"{rel} {op} ({rel} - {rel})"
            yield "projection", f"{first} ({rel} . ~{rel})"
            yield "converse", f"{first} (~{rel} . {rel})"
        else:
            q = "some" if first == "one" else "all"
            yield "singleton-extensionality", f"{q} {fresh}: {rel} | {rel} = {fresh}"
            yield "singleton-bound", f"{q} {fresh}: {rel} | {rel} in {fresh}"
            if first == "lone":
                yield "multiplicity-split", f"(some {rel} implies one {rel})"
        return

    for i, op in top:
        if i and i + 1 < len(tokens) and op in ("-", "&", "+"):
            a, b = "(" + " ".join(tokens[:i]) + ")", "(" + " ".join(tokens[i + 1 :]) + ")"
            if op == "&":
                yield "relative-complement", f"{a} - ({a} - {b})"
                yield "relative-complement", f"{b} - ({b} - {a})"
            if op == "-":
                yield "difference-partition", f"({a} + {b}) - {b}"
            if op == "+":
                yield "union-partition", f"({a} - {b}) + {b}"
                yield "union-partition", f"({b} - {a}) + {a}"
            return


def expansions(context, source):
    ts = list(lex(source))
    used = set(ts) | set(lex(context))
    fresh = next("V" + str(i) for i in range(256) if "V" + str(i) not in used)
    values = {}
    for start, end in _sites(ts):
        for rule, replacement in identities(ts[start:end], fresh):
            text = " ".join([*ts[:start], "(" + replacement + ")", *ts[end:]])
            values.setdefault(text, rule)
    return list(values.items())


def length_ok(tokenizer, stops, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return bool(ids) and len(ids) + 1 <= LIMIT and not set(ids).intersection(stops)


def order(record, seed, parent, options):
    state = sha256(f"{record['input_key']}/{seed}/{parent}".encode()).digest()
    rng = random.Random(state)
    values = list(options)
    rng.shuffle(values)
    return deque(values)


def explore(row, menu, pivots, fits, submit, proposals=()):
    """Three independently shuffled passes share a seen set, always within one input."""
    original = row["source"]
    history, attempted = [], set()
    collapsed = None
    root = expansions(row["context"], original)
    for q in proposals:
        candidate = q["candidate"]
        if not candidate or candidate in attempted or not fits(candidate):
            continue
        attempted.add(candidate)
        item = submit(candidate, "qwen", original, q["seed"], q["ordinal"])
        history.append(item)
        if item["status"] == "collapsed":
            collapsed = candidate
        if item["status"] == "verified":
            pivots = [candidate, *pivots]
    for seed in SEEDS:
        queue = order(row, seed, original, root)
        pending = deque()
        if pivots:
            seed_parent = order(row, seed, original, pivots)[0]
            pending = order(
                row,
                seed,
                seed_parent,
                [(text, rule, seed_parent) for text, rule in expansions(row["context"], seed_parent)],
            )
        verified = 0
        for slot in range(1, BUDGET + 1):
            while pending or queue:
                if pending and (not queue or slot % 2 == 0):
                    candidate, rule, parent = pending.popleft()
                else:
                    candidate, rule = queue.popleft()
                    parent = original
                if candidate not in attempted and fits(candidate):
                    break
            else:
                break
            attempted.add(candidate)
            item = submit(candidate, rule, parent, seed, slot)
            history.append(item)
            if item["status"] == "collapsed" and collapsed is None:
                collapsed = candidate
            if item["status"] == "verified":
                verified += 1
                options = [(s, "symbolic", candidate) for s in proposal_candidates(candidate, limit=32)]
                options.extend((s, f, candidate) for s, f in expansions(row["context"], candidate))
                pending = order(row, seed, candidate, options)
                if verified == 2:
                    break
    if sum(d["status"] == "verified" for d in history) >= 2 and collapsed is None:
        # A transition is included only after checking canonical equality of the
        # actual negative example. Never manufacture the rejection label.
        fallback = [*menu["uniform32"][:3], f"not (not ({original}))"]
        for slot, text in enumerate(fallback, 1):
            if text in attempted or not fits(text):
                continue
            attempted.add(text)
            item = submit(text, "collapse-probe", original, None, slot)
            history.append(item)
            if item["status"] == "collapsed":
                break
    return history


def collision(row, n, forbidden):
    from v37_embargo import scoped

    return scoped(row, n) in forbidden


def prepare(proposal_dir):
    import v37_audit_native as native
    import v37_embargo as embargo
    import v37_hard_screen as screen
    from v37_next_native import validate

    # load_curriculum checks the embargo, pinned screen, references and input IDs.
    curriculum = screen.load_curriculum()
    test = native.schedule()
    refs = read(native.STUDY / "menus/references.json")
    held_bare = {x["source"] for x in refs.values()}
    hard = {
        r["input_key"]: r
        for r in curriculum
        if r["status"] in {"dead", "multihop"} and r["source_norm"] not in held_bare
    }
    forbidden = {
        embargo.scoped(r, n) for k, r in test.items() for n in [refs[k]["source"], *refs[k]["teachers"]]
    }
    for k, r in hard.items():
        require(
            k not in test
            and r["family"] not in embargo.HELD
            and r["split"] == "train"
            and not any(collision(r, n, forbidden) for n in [r["source_norm"], *r["teacher_keys"]]),
            "Embargoed input",
        )
    menus = indexed(rows(screen.OUT / "menus.jsonl.gz"), "input_key")
    pivots, proposals = defaultdict(list), defaultdict(list)
    for p in rows(screen.OUT / "pairs.jsonl.gz"):
        k = p["input_key"]
        if k in hard and p["multihop"] and not collision(hard[k], p["normalized_candidate"], forbidden):
            require(p["normalized_candidate"] in hard[k]["candidate_keys"], "Unverified CPU pivot")
            pivots[k].append(p["candidate"])
    if proposal_dir:
        validate(proposal_dir)
        plan = read(proposal_dir / "design.json")
        require(
            plan["screen_sha256"] == file_hash(screen.OUT / "SHA256SUMS")
            and plan["adapter_sha256"] is None
            and len(plan["seeds"]) >= 3,
            "Mismatched proposal study",
        )
        expected = {
            (a["input_key"], s, i)
            for a in plan["allocation"]
            for s in plan["seeds"]
            for i in range(1, plan["draws"] + 1)
        }
        ids = set()
        for q in rows(proposal_dir / "candidates.jsonl.gz"):
            k = q["input_key"]
            ident = (k, q["seed"], q["ordinal"])
            require(
                k in hard
                and ident not in ids
                and q["id"] == hard[k]["id"]
                and isinstance(q["candidate"], str),
                "Unregistered or repeated proposal slot",
            )
            ids.add(ident)
            proposals[k].append(q)
        require(ids == expected, "Proposal coverage drift")
    packed = [
        (r, menus[k], pivots[k], sorted(proposals[k], key=lambda q: (q["seed"], q["ordinal"])))
        for k, r in sorted(hard.items())
    ]
    return packed, forbidden


def registration(proposal_dir):
    import v37_audit_native as native
    import v37_hard_screen as screen
    from replicate import RECEIPT

    sources = [
        Path(__file__).resolve(),
        RECEIPT,
        *(
            ROOT / "scripts" / name
            for name in (
                "v37_hard_screen.py",
                "v37_embargo.py",
                "v37_timeout.py",
                "v37_next_native.py",
                "v37_law_quality.py",
                "v37_audit_native.py",
                "audit_pivot32.py",
                "fullmenu406_verify.py",
                "frontier_feedback_audit.py",
                "frontier_meter.py",
                "escape_families/logic.py",
                "escape_families/classify.py",
                "escape_families/EscapeTerms.java",
                "escape_families/stress.py",
            )
        ),
        ROOT / "rl/equality_explorer/proposals.py",
    ]
    return dict(
        commit=native.COMMIT,
        pipeline=native.PIPELINE,
        seeds=list(SEEDS),
        shards=SHARDS,
        hard_screen_sha256=file_hash(screen.OUT / "SHA256SUMS"),
        optional_proposal_manifest=file_hash(proposal_dir / "SHA256SUMS") if proposal_dir else None,
        code_sha256={str(p.relative_to(ROOT)): file_hash(p) for p in sources},
        budget=BUDGET,
        max_targets=MAX_TARGETS,
        adapter_sha256=None,
        inputs="Every train-only CPU-dead or verified multihop key in the sealed hard screen except bare test-source matches.",
        algorithm="Prioritize unique offline model completions, then source-only elementary identities. "
        "Three shuffled passes interleave root and pivot expansions, each stopping at two "
        "approved candidates or its slot budget. Each input shares one visited key set. "
        "Up to four additional probes can supply a verified CanDis-collapsed transition.",
        filters="Retain only distinct new nonteacher, nonidentity keys outside the resolved root menu "
        "and discovered CPU keys. Verify strict v3.7 outside, SAT4J 3–5, Z3 nontriviality and "
        "8/3, 8/4, 16/4 stress on any cardinality. Fresh workers and independent AST checks "
        "for every target before release. Mask all scoped held-out endpoints and teachers.",
        demonstrations="Require at least two retained normalized keys per input. Prefer model proposals, "
        "then varied templates. Alternate direct and collapsed-attempt conditions when available. "
        "Targets fit 96 Qwen tokens including EOS. No held-out catalogs or templates enter search.",
        timeout="60 s native workers. v37_timeout policy, log all retries. No credit on unresolved results.",
    )


def scorer(row, menu, workers, request, forbidden):
    import v37_audit_native as native
    from v37_timeout import checked_with_counterexample
    from v37_law_quality import certify, concise
    from escape_families.stress import stress_pair
    from v37_hard_screen import references

    ref = references([row])[row["input_key"]]
    norm, strict, wider = workers
    seen = {row["source_norm"], *row["teacher_keys"], *menu["keys"].values(), *row["candidate_keys"]}

    def submit(candidate, rule, parent, seed, slot):
        v = checked_with_counterexample(strict, row, candidate, native.SEMANTIC)
        d = dict(
            candidate=candidate,
            parent=parent,
            rule=rule,
            seed=seed,
            slot=slot,
            verification=v,
            status="rejected",
        )
        if v["status"] in ("TIMEOUT", "WORKER_ERROR"):
            raise RuntimeError(f"Unresolved verification for {row['input_key']}: {v}")
        if not v["accepted"] or not equivalent(v, 3) or v.get("pipeline") != native.PIPELINE:
            return d
        parsed = norm.normalize(row["context"], candidate)
        n = parsed["normalized_sha256"]
        d["normalized_candidate"] = n
        require(
            v["source_ast_sha256"] == row["source_ast"]
            and parsed["ast_sha256"] == v["candidate_ast_sha256"],
            "Changed AST",
        )
        if (
            parsed.get("unresolved_obligations")
            or collision(row, n, forbidden)
            or n in row["teacher_keys"]
        ):
            d["status"] = "filtered"
            return d
        if v["canonical_equal"] and v["source_ast_sha256"] != v["candidate_ast_sha256"]:
            d["status"] = "collapsed"
            return d
        if rule == "collapse-probe" or n in seen or not outside(v):
            d["status"] = "excluded"
            return d
        seen.add(n)
        check = dict(scope3=v, normalized_candidate=n, unresolved=[])
        if not eligible_at_three(check, ref):
            return d
        d["scopes4_5"] = wider.check({**row, "candidate": candidate})["checks"]
        if decision(dict(check, scopes4_5=d["scopes4_5"]), ref) != "verified":
            return d
        args = dict(context=row["context"], source=row["source"], candidate=candidate)
        t = request(id=row["input_key"], **args)
        require(
            all(t[s]["sha256"] == v[s + "_ast_sha256"] for s in ("source", "candidate")),
            "Verifier parser disagreement",
        )
        trees = {s + "_tree": t[s]["tree"] for s in ("source", "candidate")}
        d["stress"] = stress_pair(
            request, pair_id=row["input_key"] + "/" + n, **args, **trees, include_closure=False
        )
        if any(a.get("solver") != "sat4j" or a.get("mismatch") is not False for a in d["stress"]):
            d["status"] = "stress_veto"
            return d
        d["quality"] = concise(certify(row["context"], **trees))
        d["status"] = "verified" if d["quality"]["nontrivial"] else "quality_veto"
        return d

    return submit


def choose(history):
    """Prefer model-proposed and diverse keys. Never pair a spelling with itself."""
    by_key, refusals = {}, []
    for i, d in enumerate(history):
        if d["status"] == "collapsed":
            refusals.append(d)
        if d["status"] != "verified":
            continue
        key = d["normalized_candidate"]
        if key in by_key:
            raise ValueError("Repeated accepted normalized key")
        by_key[key] = (i, d)
    if len(by_key) < 2:
        return []
    chosen = []
    used = set()
    while by_key and len(chosen) < MAX_TARGETS:

        def rank(n):
            i, d = by_key[n]
            return (d["rule"] != "qwen", d["quality"]["family_id"] in used, i)

        _, d = by_key.pop(min(by_key, key=rank))
        used.add(d["quality"]["family_id"])
        rejected = None
        if len(chosen) % 2 and refusals:
            rejected = refusals[(len(chosen) // 2) % len(refusals)]["candidate"]
            require(rejected != d["candidate"], "Self-rejection")
        chosen.append((d, rejected))
    return chosen


def audit(folder, inputs, records, run):
    import v37_audit_native as native
    from v37_next_native import PASS
    from v37_timeout import checked_with_counterexample
    from v37_hard_screen import references
    from fullmenu406_verify import check_proof
    from v37_law_quality import certify, concise

    surfaces, expected = {}, {}
    refs = references(inputs.values())
    for item in records:
        k = item["input_key"]
        for slot, d in enumerate(item["history"], 1):
            if d["status"] != "verified":
                continue
            surface = k, d["candidate"]
            surfaces[surface] = dict(
                key=d["normalized_candidate"], claims={"expert": [dict(status="verified", slot=slot)]}
            )
            expected[surface] = d
    if run:
        folder.mkdir()
        with patch.object(native, "checked_native", checked_with_counterexample):
            native.check_native(folder, inputs, refs, surfaces)
    checked, borderline = check_proof(folder, inputs, refs, surfaces)
    require(
        not borderline
        and set(checked) == set(surfaces)
        and all(c["outcome"] in PASS for c in checked.values()),
        "Failed independent stress replay",
    )
    for r in rows(folder / "bounded.jsonl.gz"):
        orig = expected[r["input_key"], r["candidate"]]["verification"]
        v = r["scope3"]
        require(
            v["pipeline"] == native.PIPELINE
            and all(
                v[k] == orig[k]
                for k in (
                    "source_canonical",
                    "candidate_canonical",
                    "source_ast_sha256",
                    "candidate_ast_sha256",
                )
            ),
            "Changed proof identity",
        )
    if run:
        for r in rows(folder / "stress.jsonl.gz"):
            k = r["input_key"]
            q = concise(certify(inputs[k]["context"], r["source_tree"], r["candidate_tree"]))
            require(
                q["nontrivial"] and q == expected[k, r["candidate"]]["quality"],
                "Inconsistent Z3 quality decision",
            )


def run_shard(folder, batch, pin, base, forbidden):
    import v37_audit_native as native
    from v37_hard_screen import trace_failures
    from v37_next_native import validate, seal
    from frontier_meter import meter
    from frontier_feedback_audit import replay_tokenizer

    start = time.monotonic()
    inputs = {r["input_key"]: r for r, _, _, _ in batch}
    receipt = dict(design=pin, keys=list(inputs))
    if (folder / "SHA256SUMS").exists():
        validate(folder)
        require(read(folder / "receipt.json") == receipt, "Shard binding changed")
        return read(folder / "cost.json")
    folder.mkdir()
    write(folder / "receipt.json", receipt)
    tokenizer, stops = replay_tokenizer(base)

    def fits(text):
        return length_ok(tokenizer, stops, text)

    records, incidents, curve = [], [], []
    with TemporaryDirectory() as tmp, meter(tmp, native.RELEASE) as snapshot, trace_failures(incidents):
        Path(tmp, "observations/jdk.compiler").mkdir()

        def tick(stage):
            curve.append(
                dict(
                    stage=stage,
                    inputs=len(records),
                    wall_s=time.monotonic() - start,
                    cuda_stream_s=0,
                    **snapshot(),
                )
            )

        with native.workers() as workers, native.term_worker(Path(tmp)) as request:
            for r, menu, pivots, proposals in batch:
                submit = scorer(r, menu, workers, request, forbidden)
                history = explore(r, menu, pivots, fits, submit, proposals)
                records.append(dict(input_key=r["input_key"], history=history))
                tick("explore")
                if len(records) % 20 == 0:
                    print(f"{folder.name} explored {len(records)}/{len(batch)}", flush=True)
        audit(folder / "audit", inputs, records, True)
        tick("independent-audit")
    native.publish_rows(folder / "ledger.jsonl.gz", records)
    native.publish_rows(folder / "incidents.jsonl.gz", incidents)
    native.publish_rows(folder / "resource-curves.jsonl.gz", curve)
    costs = dict(**curve[-1], incidents=len(incidents))
    write(folder / "cost.json", costs)
    seal(folder)
    return costs


def traceback_check(batch_row, history, forbidden, fits):
    row, menu, pivots, proposals = batch_row
    remaining = deque(history)
    blocked = {row["source_norm"], *row["teacher_keys"], *menu["keys"].values(), *row["candidate_keys"]}

    def consume(candidate, rule, parent, seed, slot):
        d = remaining.popleft()
        require(
            (candidate, rule, parent, seed, slot)
            == tuple(d[k] for k in ("candidate", "rule", "parent", "seed", "slot")),
            "Proposal or order drift",
        )
        if d["status"] in ("verified", "collapsed"):
            n = d["normalized_candidate"]
            v = d["verification"]
            require(
                v["accepted"]
                and equivalent(v, 3)
                and n not in row["teacher_keys"]
                and not collision(row, n, forbidden)
                and v["source_ast_sha256"] == row["source_ast"]
                and v["candidate_ast_sha256"] != row["source_ast"],
                "Invalid demo or rejection",
            )
            if d["status"] == "verified":
                require(
                    n not in blocked
                    and outside(v)
                    and d["quality"]["nontrivial"]
                    and d["quality"]["proved"]
                    and not d["quality"]["flags"],
                    "Ineligible or repeated target",
                )
                blocked.add(n)
            else:
                require(
                    v["canonical_equal"] and v["source_canonical"] == v["candidate_canonical"],
                    "Missing collapse evidence",
                )
        return d

    explore(row, menu, pivots, fits, consume, proposals)
    require(not remaining, "Unregistered proposals")


def reduce_study(out, batches, forbidden, base, publish):
    import v37_audit_native as native
    from v37_next_native import validate
    from frontier_feedback_audit import replay_tokenizer

    tokenizer, stops = replay_tokenizer(base)
    pin = file_hash(out / "design.json")

    def fits(text):
        return length_ok(tokenizer, stops, text)

    costs, demo = [], []
    verdicts, provenance, seeds, targets, support = Counter(), Counter(), Counter(), Counter(), Counter()
    groups = 0
    pivot_targets = 0
    all_targets = []
    for i, batch in enumerate(batches):
        folder = out / "shards" / f"{i:02d}"
        validate(folder)
        inputs = {r["input_key"]: r for r, _, _, _ in batch}
        require(read(folder / "receipt.json") == dict(design=pin, keys=list(inputs)), "Unexpected shard")
        records = list(rows(folder / "ledger.jsonl.gz"))
        audit(folder / "audit", inputs, records, False)
        cost = read(folder / "cost.json")
        curve = list(rows(folder / "resource-curves.jsonl.gz"))
        require(
            len(curve) == len(records) + 1
            and curve[-1]["sat_calls"] == cost["sat_calls"]
            and all(b[k] >= a[k] for a, b in zip(curve, curve[1:]) for k in ("wall_s", "sat_calls"))
            and sum(1 for _ in rows(folder / "incidents.jsonl.gz")) == cost["incidents"],
            "Counter drift",
        )
        costs.append(dict(shard=i, **cost))
        for item, b in zip(records, batch, strict=True):
            r, _, _, proposals = b
            require(item["input_key"] == r["input_key"], "Unregistered input")
            history = item["history"]
            traceback_check(b, history, forbidden, fits)
            verdicts.update(d["status"] for d in history)
            support["neural_submissions"] += len(proposals)
            support["eligible_inputs"] += 1
            for d in history:
                if d["rule"] == "qwen":
                    support["neural_unique_tested"] += 1
                    support["neural_verified"] += int(d["status"] == "verified")
                if d["status"] == "verified":
                    seeds[str(d["seed"])] += 1
                    all_targets.append(
                        dict(
                            input_key=r["input_key"],
                            id=r["id"],
                            normalized_candidate=d["normalized_candidate"],
                            candidate=d["candidate"],
                            status=r["status"],
                            seed=d["seed"],
                            rule=d["rule"],
                            slot=d["slot"],
                            parent=d["parent"],
                            quality=d["quality"],
                            shard=i,
                        )
                    )
            chosen = choose(history)
            if not chosen:
                continue
            groups += 1
            targets[r["status"]] += 1
            for rank, (d, rejection) in enumerate(chosen):
                n = d["normalized_candidate"]
                provenance[d["rule"]] += 1
                pivot_targets += int(d["parent"] != r["source"])
                demo.append(
                    dict(
                        **{f: r[f] for f in FIELDS},
                        candidate=d["candidate"],
                        normalized_candidate=n,
                        rejected_attempt=rejection,
                        rank=rank,
                        seed=d["seed"],
                        rule=d["rule"],
                        family_id=d["quality"]["family_id"],
                        status=r["status"],
                    )
                )
    all_targets.sort(key=lambda r: (r["input_key"], r["normalized_candidate"]))
    demo.sort(key=lambda r: (r["input_key"], r["rank"]))
    require(
        len(demo) == len({(d["input_key"], d["normalized_candidate"]) for d in demo}),
        "Repeated demonstration",
    )
    summary = dict(
        inputs=groups,
        targets=len(demo),
        selected_by_status=targets,
        target_provenance=provenance,
        all_attempts=verdicts,
        verified_by_seed=seeds,
        refusal_conditioned=sum(d["rejected_attempt"] is not None for d in demo),
        pivot_targets=pivot_targets,
        sat_calls=sum(c["sat_calls"] for c in costs),
        incidents=sum(c["incidents"] for c in costs),
        cuda_stream_s=0,
        **support,
    )
    archive = out / "filtered-targets.jsonl.gz"
    ledger = out / "demonstrations.jsonl.gz"
    if publish:
        native.publish_rows(archive, all_targets)
        native.publish_rows(ledger, demo)
        write(out / "summary.json", summary)
        write(out / "resource-curves.json", costs)
    else:
        require(
            summary == read(out / "summary.json")
            and costs == read(out / "resource-curves.json")
            and list(rows(ledger)) == demo
            and list(rows(archive)) == all_targets,
            "Demonstration selection drift",
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--proposals", type=Path, help="Optional sealed Qwen proposal directory")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    from v37_next_native import seal, validate

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    start = time.monotonic()
    out = args.out.resolve()
    packed, forbidden = prepare(args.proposals)
    design = registration(args.proposals)
    batches = [packed[i::SHARDS] for i in range(min(SHARDS, len(packed)))]
    require(batches and 0 < args.jobs <= SHARDS, "Empty hard cohort or invalid worker count")
    if args.native:
        require(not (out / "SHA256SUMS").exists(), "Expert study already sealed")
        (out / "shards").mkdir(exist_ok=True, parents=True)
        if (out / "design.json").exists():
            require(read(out / "design.json") == design, "Changed protocol")
        else:
            write(out / "design.json", design)
        pin = file_hash(out / "design.json")
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            tasks = [
                executor.submit(run_shard, out / "shards" / f"{i:02d}", batch, pin, args.base, forbidden)
                for i, batch in enumerate(batches)
            ]
            for n, t in enumerate(as_completed(tasks), 1):
                print(f"Finished {n}/{len(tasks)}", t.result(), flush=True)
        summary = reduce_study(out, batches, forbidden, args.base, True)
        write(
            out / "timing.json", dict(wall_s=time.monotonic() - start, jobs=args.jobs, cuda_stream_s=0)
        )
        (out / "README.md").write_text("""# Hard training demonstrations

All eligible hits are preserved in filtered-targets.jsonl.gz, including singletons.
Each selected input has two to four distinct normalized nonteacher equivalences.
Each target passed the frozen verifier and an independent replay at scopes 3–5.
Explicit cardinality requires all three stress checks. The same Phase 1 Z3
and artifact filters apply. CanDis-collapsed attempts are condition text only.
Each target occurs once. Training code can load demonstrations.jsonl.gz directly.

The search starts with any supplied offline Qwen completions. It adds generic
source-level identities in three seeded orders and expands verified pivots.
Eligibility excludes normalized root-menu keys, prior CPU hits and scoped
held-out endpoints. Search code reads no held-out rewrite or mined rule.
Proposals, passes, vetoes, retries and metered SAT4J activity are preserved
per shard. Wall times for parallel shards overlap. GPU cost for the separate
offline Qwen sampler belongs to its own receipt.

Use PYTHONPATH=.:scripts python scripts/v37_hard_experts.py for a recount.
Supply the same --proposals directory when using a model bank. Add --native
and a fresh --out to regenerate. Install the audit Z3 pin alongside the
model environment. The base snapshot is used only for the tokenizer.
""")
        seal(out)
    else:
        validate(out)
        require(read(out / "design.json") == design, "Registration drift")
        summary = reduce_study(out, batches, forbidden, args.base, False)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
