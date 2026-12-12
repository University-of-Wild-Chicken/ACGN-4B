#!/usr/bin/env python3
"""Mine the sealed cross-archive v3.7 census and its human direct-neural subset."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from frontier_meter import meter

from v37_law_quality import (
    CLASSES,
    LIMIT,
    RELEASE,
    ROOT,
    LawEncoder,
    certify,
    declarations,
    terms_worker,
)
import z3
from audit_pivot32 import INPUTS, file_hash, indexed, read, require, rows, write
from escape_families.cohort import emit_gzip
from escape_families.run import PROVEN, references, source_hashes, tree_hash
from abstraction import synthesize
from classify import relaxed_context
import cluster
from logic import inline_lets
from rl.equality_explorer.verifier import Verifier

NATIVE = ROOT / "evidence/v3.7/next-native-audit"
STUDY = NATIVE.with_name("escape-families")
# Only the sort of the expression is needed to propose a pattern. The historical
# family prover refuses these operators unless abstracted as typed shared holes.
cluster.SET_OP.update(("RANGE", "LONEOF", "SOMEOF"))
PASS = {"outside_selection", "passed_all_stress_bounds"}
PIPELINE = "canonical-alloy-pipeline-v45-projected-support"


def validate(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        require(value == file_hash(folder / name), f"Changed evidence {folder}/{name}")


def design():
    validate(NATIVE)
    native = read(NATIVE / "design.json")
    hashes = {f"scripts/escape_families/{k}": v for k, v in source_hashes().items()}
    for path in (
        "scripts/v37_law_quality.py",
        "scripts/v37_laws.py",
        "scripts/audit_pivot32.py",
        "rl/equality_explorer/verifier.py",
        "scripts/frontier_meter.py",
        "scripts/instrumentation/SatCounter.java",
        "scripts/instrumentation/CounterProbe.java",
        "replication/inputs/cohort/dataset/examples.jsonl.gz",
        "replication/inputs/schedules/heldout.jsonl.gz",
    ):
        hashes[path] = file_hash(ROOT / path)
    return dict(
        sha256=hashes,
        adapters=native["adapters"],
        commit=native["commit"],
        pipeline=native["pipeline"],
        native_manifest_sha256=file_hash(NATIVE / "SHA256SUMS"),
        z3=z3.get_version_string(),
        rlimit=LIMIT,
        cohorts={"all": 1416, "human_direct": 181},
        representative="Model-stage first, then lexicographically smallest verified spelling.",
        quality="Z3 UNSAT over arbitrary nonempty universes without declarations or with deletion-minimized premises. Exclude neutral splices, vacuous guards, new unused or singleton quantifier slots and identical let expansions.",
        anti_unification="Refit v3.7 StructuralAntiUnifier separately on both cohorts. Require independent parent IDs. Separately abstract shared subterms of retained pairs, allowing single-parent hypotheses. Keep UNSAT schemas only as certified.",
        isolated="Retest every retained original pair after erasing all but the sufficient signature and field premises. Require strict v45 and SAT4J scopes 3, 4, 5. No eligible original surface contains #.",
        minimality="Irredundant relative to the selected declaration vocabulary and Z3 abstraction, not globally weakest. Try a finite-domain SAT witness for unknown deletions.",
    )


def collect():
    inputs = indexed(rows(INPUTS / "schedules/heldout.jsonl"), "input_key")
    data = indexed(rows(INPUTS / "cohort/dataset/examples.jsonl"), "id")
    terms = {
        (r["input_key"], r["candidate"]): r for r in rows(NATIVE / "stress.jsonl.gz")
    }
    native = {
        (r["input_key"], r["candidate"]): r for r in rows(NATIVE / "bounded.jsonl.gz")
    }
    records = []
    for pair in rows(NATIVE / "pairs.jsonl.gz"):
        if pair["pooled_stress"] not in PASS:
            continue
        k, n = pair["input_key"], pair["normalized_candidate"]
        source = inputs[k]
        arm = min(
            pair["arms"].values(), key=lambda t: (t["stage"] != "model", t["candidate"])
        )
        text = arm["candidate"]
        direct = arm["stage"] == "model"
        proof, ast = native[k, text], terms[k, text]
        require(
            proof["normalized_candidate"] == ast["normalized_candidate"] == n,
            "Normalization changed",
        )
        require(
            proof["scope3"]["pipeline"] == PIPELINE
            and proof["scope3"]["accepted"]
            and not proof["scope3"]["canonical_equal"],
            "Unverified representative",
        )
        trees = {s + "_tree": ast[s + "_tree"] for s in ("source", "candidate")}
        for s in ("source", "candidate"):
            require(
                tree_hash(trees[s + "_tree"]) == proof["scope3"][s + "_ast_sha256"],
                "AST binding changed",
            )
        require(
            "CARDINALITY" not in json.dumps(trees), "New # survivor needs stress review"
        )
        require(
            pair["origin"] == source["origin"]
            and pair["id"] == source["id"]
            and pair["origin"] == data[source["id"]]["origin"],
            "Origin mismatch",
        )
        human = direct and pair["origin"] == "alloy4fun"
        records.append(
            dict(
                **source,
                **trees,
                candidate=text,
                pair_id=k + "/" + n,
                normalized_candidate=n,
                human_parent=data[source["id"]].get("parent_id") or source["id"],
                direct=direct,
                human_neural_off_menu=human,
                support={k: v["stage"] for k, v in pair["arms"].items()},
            )
        )
    require(
        (
            len(records),
            sum(r["direct"] for r in records),
            sum(r["human_neural_off_menu"] for r in records),
        )
        == (1416, 311, 181),
        "Sealed participant count changed",
    )
    return records


def isolated_context(d, guards):
    """Reify only the guards needed for the proof. Keep field arities."""
    fields = defaultdict(list)
    for field, cols in d["fields"].items():
        owner, *rest = [
            x if f"field.{field}.{i}" in guards else "Carrier"
            for i, x in enumerate(cols)
        ]
        typ = " -> ".join(rest) if len(rest) > 1 else "set " + rest[0]
        fields[owner].append(f"{field}: {typ}")
    parent = dict(d["subset"])
    disjoint = [g.split(".")[1:] for g in guards if g.startswith("disjoint.")]
    require(
        len(disjoint) <= 1, "Need an exact encoding for multiple disjointness edges"
    )
    lines = []
    for name in ["Carrier", *d["unary"]]:
        mult = {
            (True, True): "one ",
            (False, True): "lone ",
            (True, False): "some ",
            (False, False): "",
        }[("nonempty." + name in guards, "lone." + name in guards)]
        suffix = " in Carrier"
        if name == "Carrier":
            suffix = ""
        elif "subset." + name in guards:
            suffix = " in " + parent[name]
        elif disjoint and name in disjoint[0]:
            suffix = " extends Carrier"
        lines.append(f"{mult}sig {name}{suffix} {{" + ", ".join(fields[name]) + "}")
    return "\n".join(lines)


def deletion_witnesses(r, v):
    """Store SAT obligations for each single-deletion check, including finite retries."""
    keep = v["sufficient_constraints"]
    if not keep:
        return
    e = LawEncoder(declarations(r["context"]), LIMIT)
    p, q = [
        e.formula(e.term(inline_lets(r[s + "_tree"]))) for s in ("source", "candidate")
    ]
    ax = e.axioms()
    diff = p != q
    certs = {}
    for k in keep:
        smaller = [ax[j] for j in keep if j != k]
        if v["deletion_checks"][k] == "unknown":
            for n in (2, 3, 4):
                x, *atoms = e.vars(n + 1)
                finite = z3.ForAll([x], z3.Or(*[x == a for a in atoms]))
                if e.query(diff, [*smaller, finite])[0] == "sat":
                    smaller.append(finite)
                    v["deletion_checks"][k] = "sat"
                    break
        if v["deletion_checks"][k] == "sat":
            certs[k] = e.obligation(diff, smaller)
    v["minimality_verified"] = len(certs) == len(keep)
    v["sat_deletions"] = certs


def classify(r):
    v = certify(r["context"], r["source_tree"], r["candidate_tree"])
    deletion_witnesses(r, v)
    return v


def isolated(r, strict, request):
    d = declarations(r["context"])
    context = isolated_context(d, r["classification"]["sufficient_constraints"])
    verdict = strict.score(context, r["source"], r["candidate"])
    require(
        verdict["status"] == "BOUNDED_EQUIVALENT"
        and verdict["pipeline"] == PIPELINE
        and verdict["positive_sat"]
        and verdict["negative_sat"]
        and verdict["counterexample"] is False
        and verdict["solver"] == "sat4j",
        f"Isolated replay failed: {r['pair_id']} {verdict}",
    )
    wider = [
        request(
            id=r["pair_id"],
            context=context,
            source=r["source"],
            candidate=r["candidate"],
            scope=scope,
            bitwidth=4,
        )
        for scope in (4, 5)
    ]
    require(
        all(c["solver"] == "sat4j" and not c["mismatch"] for c in wider),
        "Isolated large-scope counterexample",
    )
    return dict(
        context=context,
        scope3=verdict,
        scopes4_5=wider,
        outside=not verdict["canonical_equal"] and verdict["command_rules"] == [],
    )


def cpu(records, jobs, directory):
    started = time.perf_counter()
    with Pool(jobs) as pool:
        for r, v in zip(
            records, pool.imap(classify, records, chunksize=8), strict=True
        ):
            r["classification"] = v
    print("Classified", len(records), flush=True)
    curve = []
    isolated_count = 0
    with TemporaryDirectory() as tmp, meter(
        tmp, RELEASE
    ) as snapshot, terms_worker() as request, Verifier(CLASSES, RELEASE, 60) as strict:
        for i, r in enumerate(records, 1):
            v = r["classification"]
            relaxed = request(
                id=r["pair_id"],
                context=relaxed_context(declarations(r["context"])),
                source=r["source"],
                candidate=r["candidate"],
                scope=5,
                bitwidth=4,
            )
            require(
                relaxed["solver"] == "sat4j"
                and not (v["unconditional"] and relaxed["mismatch"]),
                "Relaxed counterexample contradicts proof",
            )
            v["relaxed_alloy"] = relaxed
            # Unknown is not evidence of necessity. Try a concrete native
            # counterexample with the remaining guards, one deletion at a time.
            if v["proved"] and not v["minimality_verified"]:
                native = {}
                for k, status in v["deletion_checks"].items():
                    if status != "unknown":
                        continue
                    keep = [j for j in v["sufficient_constraints"] if j != k]
                    context = isolated_context(declarations(r["context"]), keep)
                    answer = request(
                        id=r["pair_id"],
                        context=context,
                        source=r["source"],
                        candidate=r["candidate"],
                        scope=5,
                        bitwidth=4,
                    )
                    if answer["mismatch"]:
                        native[k] = dict(context=context, **answer)
                v["native_deletions"] = native
                v["minimality_verified"] = len(native) + len(v["sat_deletions"]) == len(
                    v["sufficient_constraints"]
                )
            if v["nontrivial"]:
                r["isolated"] = isolated(r, strict, request)
                isolated_count += 1
            curve.append(
                dict(
                    pairs=i,
                    isolated=isolated_count,
                    **snapshot(),
                    wall_seconds=time.perf_counter() - started,
                    cuda_stream_seconds=0,
                )
            )
            if i % 250 == 0:
                print(curve[-1], flush=True)
    emit_gzip(directory / "cpu-curves.jsonl.gz", curve)
    emit_gzip(directory / "classified.jsonl.gz", records)


def mine(cohort):
    started = time.perf_counter()
    with terms_worker() as request:
        mined = cluster.cluster(cohort, request, LIMIT)
    print("Proposals", len(cohort), len(mined["proposals"]), flush=True)
    retained = [r for r in cohort if r["classification"]["nontrivial"]]
    abstract = synthesize(retained, LIMIT)
    print("Templates", len(retained), len(abstract["rules"]), flush=True)
    return dict(
        miner=mined,
        abstraction=abstract,
        wall_seconds=time.perf_counter() - started,
        records=cohort,
    )


def mine_job(args):
    name, records, out = args
    cohort = (
        records if name == "all" else [r for r in records if r["human_neural_off_menu"]]
    )
    report = mine(cohort)
    emit_gzip(out / (name + ".jsonl.gz"), [report])


def count(records):
    retained = [r for r in records if r["classification"]["nontrivial"]]
    return dict(
        pairs=len(records),
        inputs=len({r["input_key"] for r in records}),
        classification=Counter(r["classification"]["category"] for r in records),
        flags_overlapping=Counter(
            f for r in records for f in r["classification"]["flags"]
        ),
        excluded=sum(r["classification"]["trivial"] for r in records),
        proved=sum(r["classification"]["proved"] for r in records),
        deletion_minimal=sum(
            r["classification"]["minimality_verified"] for r in records
        ),
        relaxed_counterexamples=sum(
            r["classification"]["relaxed_alloy"]["mismatch"] for r in records
        ),
        retained=len(retained),
        retained_inputs=len({r["input_key"] for r in retained}),
        retained_parents=len({r["human_parent"] for r in retained}),
        retained_categories=Counter(r["classification"]["category"] for r in retained),
        retained_exact_edit_shapes=len(
            {r["classification"]["family_id"] for r in retained}
        ),
        outside_in_isolation=sum(r["isolated"]["outside"] for r in retained),
    )


def stats(records, mined, abstract):
    return dict(
        **count(records),
        candidate_regions=mined["candidate_groups"],
        proposed_patterns=Counter(p["proof"]["status"] for p in mined["proposals"]),
        retained_with_certified_pattern=sum(
            r["classification"]["nontrivial"]
            and bool(r["certified_local_schemas"] or r["guarded_local_schemas"])
            for r in records
        ),
        certified_shared_subterm_templates=len(abstract["rules"]),
        retained_with_shared_subterm_template=sum(
            bool(r.get("abstraction_cover")) for r in records
        ),
    )


def result_text(summary):
    all_, human = summary["all"], summary["human_direct"]
    direct = summary["direct"]
    table = []
    for label, st in [
        ("All pairs", all_),
        ("Direct model", direct),
        ("Human direct model", human),
    ]:
        a = st["retained_categories"]
        table.append(
            f"| {label} | {st['pairs']} | {st['excluded']} | {a['unconditional']} | "
            f"{a['declaration_guarded']} | {st['retained']} | {st['retained_inputs']} |"
        )
    return f"""# CanDis v3.7 escape catalog

The unit is an input and normalized candidate. The 12 archived arms supplied {all_['pairs']} surviving pairs on {all_['inputs']} inputs. The independent native replay in [next-native-audit](../next-native-audit/) checks every credited spelling. A pair is direct if at least one first promotion was neural. We use the lexicographically first neural spelling when available, otherwise the first mutation spelling. Per-run comparisons classify the actual spelling from each run.

| Cohort | Pairs | Excluded | Unconditional retained | Guarded retained | Retained | Inputs retained |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

All {all_['proved']} equivalences passed the unbounded Z3 check in the translated fragment. {all_['relaxed_counterexamples']} had native counterexamples at scope 5 after dropping declarations. Every retained pair survived removal of all but its selected premises, both source polarities at scope 3, SAT4J comparison at 3, 4 and 5, and a strict CanDis v3.7 disagreement in isolation. All cardinality-bearing proposals had already failed upstream stress tests. We checked that no retained endpoint contains a cardinality node.

## How much survives filtering

Flag counts overlap. Across the full census, {all_['flags_overlapping']['declaration_tautology_splice']} had a new constant operand provable independently under the declarations, {all_['flags_overlapping']['vacuous_or_singleton_binder']} had a new unused or singleton quantifier slot, and {all_['flags_overlapping']['vacuous_guard']} had a redundant guard. Among human direct pivots the respective counts were {human['flags_overlapping']['declaration_tautology_splice']}, {human['flags_overlapping']['vacuous_or_singleton_binder']} and {human['flags_overlapping']['vacuous_guard']}.

The filter resolves shadowing by de Bruijn index. A use in a later domain counts as a use. It cancels inherited slot and constant-operand occurrences before flagging additions. It includes false disjuncts, negating wrappers, and the implicit conjunct in membership with multiplicity. For example, with singleton V0, \`V0 in lone R\` adds the already valid test \`lone V0\`. A nested named multiplicity guard must be replaceable by a Boolean constant with both complete endpoints still equivalent. These conservative flags indicate low-value edit patterns. A retained pair can still be a routine syntactic variation.

## Repeated structure

StructuralAntiUnifier from the frozen release was fitted independently to both cohorts over typed edits from different human parents. In the pooled run, {all_['candidate_regions']} candidate groups produced {sum(all_['proposed_patterns'].values())} distinct patterns. Only {all_['retained_with_certified_pattern']} retained pairs matched a certified cross-parent pattern. The repeated law replaces singleton nonmembership by universal disequality. The separate human fit covers {human['retained_with_certified_pattern']} retained pairs. This limited recurrence is important when interpreting the raw count.

A second pass allowed templates from one parent by abstracting shared subterms and checking arbitrary, scope-dependent holes in Z3. It certified {all_['certified_shared_subterm_templates']} templates covering {all_['retained_with_shared_subterm_template']} retained pairs. Distinct exact edit shapes, templates, and independent mathematical laws measure different things. The [selected Lean proofs](../escape-laws-lean/) cover concrete examples and their stated generalizations. The whole ledger does not have a Lean correspondence proof.

## Proof boundary and replay

Signature predicates and field relations start unconstrained over an arbitrary nonempty sort. Premises encode subset, primitive disjointness, field columns and named singleton lower and upper bounds. Identical closure terms share an arbitrary binary relation indexed by their lexical dependencies. For positive transitive closure of a named field, a retained column premise also types that endpoint of every nonempty path. Reflexive closure gets no such implication. This overapproximation supports UNSAT proofs. The translator and the link from Alloy AST to SMT remain trusted code.

A premise set is irredundant in this vocabulary when removing each retained member admits a countermodel. We store SAT obligations for single deletions and concrete SAT4J witnesses for any unresolved deletions. This does not establish a unique or globally weakest guard. The isolated replay reifies the selected premises on a common carrier. The carrier name may replace a field owner where its original column restriction was dropped.

* [laws.tsv](laws.tsv) lists every retained pair and its sufficient constraints. [human-direct-laws.tsv](human-direct-laws.tsv) is the retained subset from the separate human fit.
* The two compressed pair ledgers include all accepted and excluded pairs, the exact ASTs, classification, guard checks, isolated checks and supporting arms. The compressed pattern files contain proposals including failed generalizations. Each positive SMT receipt points into the content-addressed obligations ledger. The \`sat_deletion_ids\` field links to SAT obligations.
* [Resource curves](cpu-curves.jsonl.gz) count measured SAT4J backend entries including Rewarder, cumulative wall seconds through the isolated phase, and zero GPU use. Mining wall time is given separately per fit in [summary.json](summary.json). These are audit costs. Online search costs remain in the upstream study.
* From the repository root install \`z3-solver==4.15.4.0\` in a Python 3.10+ environment and run \`python scripts/v37_laws.py --replay\`. Rebuilding needs the pinned v3.7 verifier build and a fresh output path, for example \`python scripts/v37_laws.py --output build/rebuilt-laws\`. Runtime fields vary across machines. The manifest commits to this measured run.
"""


def publish(directory, scratch, reports):
    import csv

    sat, unsat = {}, {}
    curve = list(rows(scratch / "cpu-curves.jsonl.gz"))
    emit_gzip(directory / "cpu-curves.jsonl.gz", curve)
    summary = dict(native_cost=curve[-1], mining_seconds={})
    for name, report in reports.items():
        records, mined, abstract = (
            report[k] for k in ("records", "miner", "abstraction")
        )
        summary[name] = stats(records, mined, abstract)
        summary["mining_seconds"][name] = report["wall_seconds"]
        if name == "all":
            summary["direct"] = count([r for r in records if r["direct"]])
        prefix = "" if name == "all" else "human-direct-"
        with (directory / (prefix + "laws.tsv")).open("w", newline="") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(
                [
                    "input_key",
                    "normalized_candidate",
                    "origin",
                    "direct",
                    "source",
                    "candidate",
                    "category",
                    "sufficient_constraints",
                    "family_id",
                    "certified_template",
                    "declarations",
                ]
            )
            for r in records:
                v = r["classification"]
                ids = {}
                for guard, q in v.pop("sat_deletions", {}).items():
                    key = sha256(q.encode()).hexdigest()
                    ids[guard] = key
                    sat[key] = q
                v["sat_deletion_ids"] = ids
                if v["nontrivial"]:
                    writer.writerow(
                        [
                            r["input_key"],
                            r["normalized_candidate"],
                            r["origin"],
                            r["direct"],
                            r["source"],
                            r["candidate"],
                            v["category"],
                            " ".join(v["sufficient_constraints"]),
                            v["family_id"],
                            r.get("abstraction_cover"),
                            " ".join(r["context"].split()),
                        ]
                    )
        emit_gzip(directory / (prefix + "pairs.jsonl.gz"), references(records, unsat))
        emit_gzip(
            directory / (prefix + "patterns.json.gz"),
            [references(dict(anti_unifiers=mined, abstractions=abstract), unsat)],
        )
    require(not sat.keys() & unsat.keys(), "Conflicting certificate hashes")
    obligations = [
        dict(id=k, smt2=q, expected=result)
        for result, ledger in (("sat", sat), ("unsat", unsat))
        for k, q in sorted(ledger.items())
    ]
    emit_gzip(directory / "obligations.jsonl.gz", obligations)
    summary["obligations"] = Counter(o["expected"] for o in obligations)
    write(directory / "summary.json", summary)
    (directory / "README.md").write_text(result_text(summary))
    (directory / "SHA256SUMS").write_text(
        "".join(
            f"{file_hash(p)}  {p.name}\n"
            for p in sorted(directory.iterdir())
            if p.name != "SHA256SUMS"
        )
    )


def check_smt(q):
    require(q["id"] == sha256(q["smt2"].encode()).hexdigest(), "SMT digest changed")
    for seed in (0, 1, 2, 3):
        ctx = z3.Context()
        solver = z3.Solver(ctx=ctx)
        solver.set(rlimit=1000000 if seed == 0 else 4000000, random_seed=seed)
        solver.from_string(q["smt2"])
        result = str(solver.check())
        if result != "unknown":
            break
    require(result == q["expected"], "SMT replay failed " + q["id"])


def replay(directory, jobs):
    validate(directory)
    require(
        design() == read(directory / "design.json"), "Study inputs or source changed"
    )
    summary = read(directory / "summary.json")
    base = collect()
    certs = list(rows(directory / "obligations.jsonl.gz"))
    ids = {q["id"]: q["expected"] for q in certs}
    require(
        len(ids) == len(certs) and Counter(ids.values()) == summary["obligations"],
        "Certificate count changed",
    )
    seen = set()

    def visit(x):
        if isinstance(x, list):
            for c in x:
                visit(c)
        if isinstance(x, dict):
            for k, item in x.items():
                if k in ("smt2_ids", "sat_deletion_ids"):
                    sat = k == "sat_deletion_ids"
                    for key in item.values() if sat else item:
                        require(
                            ids[key] == ("sat" if sat else "unsat"),
                            "Wrong obligation polarity",
                        )
                        seen.add(key)
                else:
                    visit(item)

    for name in ("all", "human_direct"):
        prefix = "" if name == "all" else "human-direct-"
        records = list(rows(directory / (prefix + "pairs.jsonl.gz")))
        patterns = read(directory / (prefix + "patterns.json.gz"))
        mined, abstract = patterns["anti_unifiers"], patterns["abstractions"]
        require(summary[name] == stats(records, mined, abstract), "Summary drift")
        visit(patterns)
        visit(records)
        for p in mined["proposals"] + abstract["rules"]:
            if p["proof"]["status"] in PROVEN:
                require(p["proof"]["smt2_ids"], "Missing positive pattern proof")
        expected = [x for x in base if name == "all" or x["human_neural_off_menu"]]
        for r, ref in zip(records, expected, strict=True):
            require(all(r[k] == v for k, v in ref.items()), "Changed representative")
            v = r["classification"]
            require(
                v["proved"] and v["smt2_ids"] and v["minimality_verified"],
                "Incomplete proof",
            )
            require(
                v["unconditional"] != v["relaxed_alloy"]["mismatch"],
                "Relaxed witness drift",
            )
            require(v["nontrivial"] == (not v["flags"]), "Inconsistent filter")
            controls = v.get("native_deletions", {})
            require(
                set(v["sufficient_constraints"])
                == set(controls) | set(v["sat_deletion_ids"]),
                "Missing deletion check",
            )
            require(
                all(
                    c["mismatch"] and c["source"] != c["candidate"] and c["assignments"]
                    for c in controls.values()
                ),
                "Missing concrete witness",
            )
            if v["nontrivial"]:
                isolated = r["isolated"]
                strict = isolated["scope3"]
                require(
                    isolated["outside"]
                    and not strict["canonical_equal"]
                    and strict["pipeline"] == PIPELINE
                    and strict["accepted"]
                    and strict["positive_sat"]
                    and strict["negative_sat"]
                    and [x["scope"] for x in isolated["scopes4_5"] if not x["mismatch"]]
                    == [4, 5],
                    "Isolated case missing independent evidence",
                )
    require(seen == set(ids), "Missing or orphaned SMT obligations")
    with Pool(jobs) as pool:
        pool.map(check_smt, certs, chunksize=8)
    print(
        "Replayed",
        summary["obligations"],
        "retained",
        summary["all"]["retained"],
        "human direct",
        summary["human_direct"]["retained"],
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument("--output", type=Path, default=STUDY)
    opts = cli.parse_args()
    if not opts.replay:
        out = opts.output
        out.mkdir(parents=True, exist_ok=False)
        write(out / "design.json", design())
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            records = collect()
            cpu(records, opts.jobs, work)
            names = ("all", "human_direct")
            with Pool(min(2, opts.jobs)) as pool:
                pool.map(mine_job, [(name, records, work) for name in names])
            publish(
                out, work, {name: read(work / (name + ".jsonl.gz")) for name in names}
            )
    replay(opts.output, opts.jobs)


if __name__ == "__main__":
    main()
