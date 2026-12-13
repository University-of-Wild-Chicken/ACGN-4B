"""Conservative two-hop normalized support for the empty-frontier symbolic control.

No search, equivalence verifier or policy is used. Only the unchanged novelty
normalizer can issue SAT queries. The observer's two sanity checks are separate.
"""

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time

from audit_pivot32 import ROOT, file_hash, indexed, read, require, rows, write
from frontier_feedback_audit import replay_tokenizer
from frontier_meter import meter
from rl.equality_explorer.rewrite_normalizer import RewriteNormalizer
from v37_audit_native import COMMIT, NORMALIZER, RELEASE, STUDY, publish_rows, schedule
from v37_next_native import PINS, seal, validate
import v37_hard_experts as expert

OUT = STUDY.parent / "expanded-support"
CONTROL = STUDY.parent / "expanded-control"
TRAINING = STUDY.parent / "hard-experts"
TRAINING_PIN = "c79654c2a4cba53e90c04387292c4f9d8806504737ae929556558b2e5ca1c105"
PHASES = ("roots", "descendants", "fallback")
HEX = re.compile(r"[a-f0-9]{64}")


def inputs():
    validate(STUDY, PINS[STUDY])
    all_inputs = schedule()
    selected = indexed(read(STUDY / "handoff.json")["allocation"], "input_key")
    menus = indexed(rows(STUDY / "menus/menus.jsonl.gz"), "input_key")
    require(
        len(selected) == 409
        and len(all_inputs) == 649
        and sum(v["origin"] == "alloy4fun" for v in selected.values()) == 217,
        "Changed v3.7 handoff",
    )
    result = []
    for k, v in sorted(selected.items()):
        r, m = all_inputs[k], menus[k]
        require(
            v["id"] == r["id"] == m["id"]
            and v["origin"] == r["origin"]
            and not m["raw_unresolved"]
            and set(m["raw"]) == m["keys"].keys(),
            "Unresolved menu",
        )
        result.append((r, m))
    return result


def design():
    validate(TRAINING, TRAINING_PIN)
    spec = read(TRAINING / "design.json")
    require(all(file_hash(ROOT / p) == h for p, h in spec["code_sha256"].items()), "Expert generator drift")
    require(
        list(expert.SEEDS) == spec["seeds"] and expert.BUDGET == spec["budget"] == 6 and expert.LIMIT == 96,
        "Scheduler drift",
    )
    manifest = read(NORMALIZER / "build.json")
    for name, h in manifest["code_sha256"].items():
        require(file_hash(ROOT / "rl/equality_explorer" / name) == h, "Wrong normalizer sources")
    require(
        file_hash(NORMALIZER / "build.json") == read(STUDY / "menus/summary.json")["normalizer_sha256"],
        "Wrong native normalizer",
    )
    sources = [
        Path(__file__).resolve(),
        ROOT / "scripts/frontier_meter.py",
        ROOT / "scripts/instrumentation/SatCounter.java",
        ROOT / "scripts/instrumentation/CounterProbe.java",
        ROOT / "scripts/frontier_feedback_audit.py",
        ROOT / "rl/equality_explorer/vocab.py",
    ]
    return dict(
        commit=COMMIT,
        inputs=409,
        human=217,
        cpu_manifest_sha256=PINS[STUDY],
        expert_manifest_sha256=TRAINING_PIN,
        code=spec["code_sha256"],
        driver_sha256={str(f.relative_to(ROOT)): file_hash(f) for f in sources},
        normalizer_sha256=file_hash(NORMALIZER / "build.json"),
        normalizer_profile=manifest["profile"],
        adapter_sha256=None,
        models=0,
        tokenizer_sha256=file_hash(ROOT / "replication/qwen3.5-4b.json"),
        model_proposals=0,
        initial_pivots=0,
        original_seeds=list(expert.SEEDS),
        slots_per_seed=expert.BUDGET,
        stop_after_verified=2,
        max_root_tokens_including_eos=expert.LIMIT,
        symbolic_children_limit=32,
        support="Union by input and normalized key of all uncapped original menu keys, every source expansion, "
        "all first 32 symbolic proposals and all expansions of each typed length-eligible root, "
        "and the four possible fallback spellings. Keep overlength leaves. Ignore eligibility, "
        "order, early stopping, identity, teacher, quality and acceptance gates except at promotion "
        "where the exact tokenizer limit and a resolved Boolean parse are necessary.",
        unresolved="Retain the exact key and any unproved removal obligations. The scorer cannot credit an "
        "unresolved candidate. Including its key can only enlarge the exclusion set.",
        boundary="At most one earlier success can influence any scored attempt in a pass. The queue "
        "created on a second success is never sampled and is not transferred to the next pass. "
        "Separately union recorded generated keys to exclude these unattempted third-hop tails.",
        costs="One serial CPU worker. SAT4J entries measured in the unchanged normalizer by the Java meter "
        "after its two isolated calibration probes. No equivalence verifier, policy or GPU.",
    )


def normalize(context, text, worker):
    """Only known Alloy parse/type failures can be classified as ineligible."""
    try:
        result = worker.normalize(context, text)
    except RuntimeError as e:
        prefix = f"Cannot normalize resolved formula {text!r} in {context!r}: "
        if not str(e).startswith(prefix):
            raise
        detail = ast.literal_eval(str(e)[len(prefix) :])
        error = detail.get("error", "")
        if not error.startswith(
            ("Type error", "Syntax error", "java.lang.IllegalArgumentException: Expected resolved formula")
        ):
            raise
        return dict(normalized_candidate=None, error=error.splitlines()[0])
    require(
        HEX.fullmatch(result["normalized_sha256"]),
        f"Unresolved normalized candidate {text!r}: {result}",
    )
    return dict(
        normalized_candidate=result["normalized_sha256"],
        ast=result["ast_sha256"],
        sat_queries=result["sat_queries"],
        unresolved_obligations=result.get("unresolved_obligations", []),
    )


def child_surfaces(context, source):
    return set(expert.proposal_candidates(source, limit=32)) | {
        s for s, _ in expert.expansions(context, source)
    }


def enumerate_input(row, menu, fits, normal):
    """Exhaust the superset without calling explore, its submit callback, or a SAT verifier."""
    context, source = row["context"], row["source"]
    roots = {s for s, _ in expert.expansions(context, source)}
    parsed = {s: normal(context, s) for s in sorted(roots)}
    eligible = {s for s in roots if parsed[s]["normalized_candidate"] is not None and fits(s)}
    children = set()
    for parent in sorted(eligible):
        children.update(child_surfaces(context, parent))
    fallback = {*menu["uniform32"][:3], f"not (not ({source}))"}
    for s in sorted((children | fallback) - roots):
        parsed[s] = normal(context, s)
    proof = dict(input_key=row["input_key"], eligible_roots=sorted(eligible), surfaces=parsed)
    return proof, collect(row, menu, proof, roots, children, fallback)


def collect(row, menu, proof, roots, children, fallback):
    parsed = proof["surfaces"]
    require(parsed.keys() == roots | children | fallback, "Incomplete or unexpected surface inventory")
    for s, item in parsed.items():
        n = item["normalized_candidate"]
        if n is None:
            require(
                item["error"].startswith(
                    (
                        "Type error",
                        "Syntax error",
                        "java.lang.IllegalArgumentException: Expected resolved formula",
                    )
                ),
                "Unknown parse failure",
            )
        else:
            require(HEX.fullmatch(n) and HEX.fullmatch(item["ast"]), "Invalid normalization receipt")
        if s in menu["keys"]:
            require(menu["keys"][s] == n, "Different key for a sealed root menu spelling")

    def values(texts):
        return sorted({parsed[t]["normalized_candidate"] for t in texts} - {None})

    groups = dict(
        roots=values(roots),
        descendants=values(children),
        fallback=values(fallback),
        original_menu=sorted(set(menu["keys"].values()) - {None}),
    )
    keys = sorted(set().union(*groups.values()))
    return dict(
        input_key=row["input_key"],
        id=row["id"],
        origin=row["origin"],
        keys=keys,
        **groups,
        root_spellings=len(roots),
        eligible_roots=len(proof["eligible_roots"]),
        child_spellings=len(children),
        fallback_spellings=len(fallback),
        spellings=len(parsed),
        untyped=sum(v["normalized_candidate"] is None for v in parsed.values()),
        unresolved=sum(bool(v.get("unresolved_obligations")) for v in parsed.values()),
    )


def rebuild(row, menu, proof, fits):
    roots = {s for s, _ in expert.expansions(row["context"], row["source"])}
    eligible = sorted(
        s for s in roots if proof["surfaces"][s]["normalized_candidate"] is not None and fits(s)
    )
    require(proof["eligible_roots"] == eligible and proof["input_key"] == row["input_key"], "Promotion drift")
    children = set()
    for p in eligible:
        children.update(child_surfaces(row["context"], p))
    fallback = {*menu["uniform32"][:3], f"not (not ({row['source']}))"}
    return collect(row, menu, proof, roots, children, fallback)


def run(out, batch, fits):
    start = time.monotonic()
    costs, table = [], []
    with TemporaryDirectory() as tmp, meter(tmp, RELEASE) as snapshot, RewriteNormalizer(
        NORMALIZER, RELEASE
    ) as norm:

        def proofs():
            for i, (r, m) in enumerate(batch, 1):
                norm.normalize.cache_clear()
                proof, support = enumerate_input(r, m, fits, lambda c, s: normalize(c, s, norm))
                table.append(support)
                costs.append(
                    dict(
                        inputs=i,
                        input_key=r["input_key"],
                        wall_s=time.monotonic() - start,
                        cuda_stream_s=0,
                        normalizer_requests=norm.sequence,
                        **snapshot(),
                    )
                )
                if i % 20 == 0 or i == len(batch):
                    print(
                        f"{i}/{len(batch)} inputs, {norm.sequence} spellings, "
                        f"{costs[-1]['sat_calls']} internal SAT4J calls, {costs[-1]['wall_s']:.1f}s",
                        flush=True,
                    )
                yield proof

        publish_rows(out / "surfaces.jsonl.gz", proofs())
    publish_rows(out / "support.jsonl.gz", table)
    write(out / "resource-curves.json", costs)


def recount(out, batch, fits):
    totals = Counter()
    curves = read(out / "resource-curves.json")
    for i, ((r, m), proof, sup, cost) in enumerate(
        zip(batch, rows(out / "surfaces.jsonl.gz"), rows(out / "support.jsonl.gz"), curves, strict=True), 1
    ):
        require(sup == rebuild(r, m, proof, fits), "Support key mismatch")
        counts = {
            f: sup[f]
            for f in (
                "spellings",
                "eligible_roots",
                "untyped",
                "root_spellings",
                "child_spellings",
                "unresolved",
            )
        }
        counts.update(
            keys=len(sup["keys"]),
            inputs=1,
            human=int(sup["origin"] == "alloy4fun"),
            sat_queries=sum(v.get("sat_queries", 0) for v in proof["surfaces"].values()),
        )
        totals.update(counts)
        require(
            cost["input_key"] == r["input_key"]
            and cost["inputs"] == i
            and cost["normalizer_requests"] == totals["spellings"]
            and cost["cuda_stream_s"] == 0
            and cost["rewarder_sat_calls"] == 0,
            "Wrong costs or normalization count",
        )
    require(
        all(
            b[k] >= a[k]
            for a, b in zip(curves, curves[1:])
            for k in ("sat_calls", "wall_s", "alloy_commands")
        ),
        "Decreasing cost",
    )
    tail = curves[-1]
    require(totals["sat_queries"] == tail["alloy_commands"], "Unaccounted solver commands")
    return dict(totals, sat_calls=tail["sat_calls"], cuda_stream_s=0, wall_s=tail["wall_s"])


def compare_control(out, control):
    validate(control)
    generated = defaultdict(dict)
    ledger = control / "generated.jsonl.gz"
    for d in rows(ledger):
        key = d["input_key"]
        require(d["candidate"] not in generated[key], "Duplicate generated spelling")
        generated[key][d["candidate"]] = d
    counts = Counter()
    for proof in rows(out / "surfaces.jsonl.gz"):
        observed = generated.pop(proof["input_key"], {})
        for text, d in observed.items():
            counts["generated"] += 1
            counts["attempted"] += int(d["attempted"])
            item = proof["surfaces"].get(text)
            if item is not None:
                require(item["normalized_candidate"] == d["normalized_candidate"], "Different normalized key")
                counts["covered"] += 1
                continue
            require(not d["attempted"] and d["paths"], "Missing actual symbolic attempt")
            for p in d["paths"]:
                parent = p["parent"]
                require(
                    p["stage"] == "pivot"
                    and parent in proof["surfaces"]
                    and parent in observed
                    and not observed[parent]["root"]
                    and observed[parent]["attempted"]
                    and observed[parent]["status"] == "verified",
                    "Unexpected out-of-support generation",
                )
            counts["unattempted_third_hop_spellings"] += 1
    require(not generated, "Unexpected input in control")
    return dict(counts, generated_sha256=file_hash(ledger))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--base", type=Path, default=expert.BASE)
    parser.add_argument("--native", action="store_true", help="Build a new support inventory")
    parser.add_argument(
        "--crosscheck", action="store_true", help="Compare the sealed control and print the receipt"
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if args.crosscheck:
        validate(out)
        print(json.dumps(compare_control(out, CONTROL), sort_keys=True))
        return
    batch = inputs()
    tokenizer, stops = replay_tokenizer(args.base)

    def fits(s):
        return expert.length_ok(tokenizer, stops, s)

    reg = design()
    if args.native:
        out.mkdir(parents=True, exist_ok=False)
        write(out / "design.json", reg)
        run(out, batch, fits)
    else:
        validate(out)
        require(read(out / "design.json") == reg, "Changed source or input pins")
    summary = recount(out, batch, fits)
    if args.native:
        write(out / "summary.json", summary)
        if (CONTROL / "SHA256SUMS").exists():
            write(out / "control-crosscheck.json", compare_control(out, CONTROL))
        (out / "README.md").write_text(
            """# Conservative symbolic support

Each row in support.jsonl.gz contains the sorted collection of normalized keys
for one original residual input. Join on input_key and test membership in keys.
The component lists roots, descendants, fallback and original_menu overlap.

Within each pass the symbolic control starts with an empty pending queue.
Before the first success, only source expansions can be selected. A success
can supply its first 32 symbolic proposals and every expansion. A second
success ends that pass before another draw. No pending queue crosses a pass
boundary. All root expansions that parse as predicates and fit the pinned
tokenizer limit are expanded even if the verifier would reject them.
Overlength leaves, skipped options and all original raw menu keys are retained.
The normalized keys of surfaces with unresolved removal obligations also
remain in the support. These surfaces cannot earn a verified discovery.
Membership therefore overestimates the searchable space.

The scheduler builds a final queue even when its second success immediately
stops the pass. Unattempted third-hop tails are outside the two-hop guarantee.
For the stronger exclusion of every materialized proposal, also union the
actual normalized keys in ../expanded-control/generated.jsonl.gz by input.

The normalizer is unmodified. Its own SAT queries decide conjunction and
carrier removals. No verifier search, model inference or GPU runs here.
Wall time and SAT4J counters cover support generation, including the setup of
the calibrated meter. They exclude prior archive validation and recount.
The two separate meter sanity probes are outside the measured SAT counts.

From the repository root in the pinned model environment, use
`PYTHONPATH=.:scripts python scripts/v37_expanded_support.py` for a structural
recount. Add `--native --out build/fresh-support` for a fresh normalization pass.
Add `--crosscheck` after the independent expanded control is sealed.
"""
        )
        seal(out)
    else:
        require(read(out / "summary.json") == summary, "Totals changed")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
