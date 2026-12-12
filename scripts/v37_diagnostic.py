"""Matched verifier feedback on the archived unreached human CPU residual.

Run prepare, covariates, series and check in that order. See docs/v37-diagnostic.md.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest.mock import patch

from audit_pivot32 import ROOT, indexed, read, require, rows, write
from frontier_feedback_audit import replay_tokenizer
from frontier_model import HORIZON
from full_menu_series import FILES, run
from replicate import digest
import residual_search
from rl.equality_explorer.data import alpha_key
from rl.equality_explorer.exclusion_mutation import write_json
import v37_audit_native as native
from v37_cpu import frontier_type
import v37_feedback
from v37_feedback import ARMS, FeedbackPolicy, audit_prompts, check_pair
from v37_next_native import OUT as ARCHIVE, PASS, PINS, seal, validate
import v37_next_search as search
import v37_timeout

STUDY = search.BASELINE.parent / "diagnostic-feedback"
DRIVER = Path(__file__).resolve()
FEEDBACK = Path(v37_feedback.__file__).resolve()
SEEDS = (7497, 7498, 7499)
SELECTION = "Unreached human inputs in the original 12 v3.7 arms after independent adjudication."
ALLOCATION = "Retain each selected input's original 12 or 13 probes and order from the full CPU handoff."


def selected_allocation():
    """Selection is fixed by the two historical archives, independent of new evaluations."""
    validate(ARCHIVE)
    eligible = read(search.BASELINE / "handoff.json")["allocation"]
    unreached = indexed(read(ARCHIVE / "unreached-human.json"), "input_key")
    reached = {r["input_key"] for r in rows(ARCHIVE / "pairs.jsonl.gz") if r["pooled_stress"] in PASS}
    humans = {r["input_key"]: r for r in eligible if r["origin"] == "alloy4fun"}
    require(
        len(eligible) == 409
        and len(humans) == 217
        and len(unreached) == 146
        and unreached == {k: r for k, r in humans.items() if k not in reached},
        "Wrong historical residual",
    )
    return [{k: r[k] for k in ("id", "input_key", "draws")} for r in eligible if r["input_key"] in unreached]


def restrict(screen, allocation):
    chosen = indexed(allocation, "input_key")
    residual = [r for r in screen.residual if r["input_key"] in chosen]
    require(
        all(r["origin"] == "alloy4fun" for r in residual)
        and allocation
        == [
            dict(id=r["id"], input_key=r["input_key"], draws=screen.budgets[r["input_key"]]) for r in residual
        ],
        "Reordered input or reassigned dose",
    )
    return replace(
        screen,
        residual=residual,
        **{
            field: {k: getattr(screen, field)[k] for k in chosen}
            for field in ("prefix", "references", "menus", "budgets")
        },
    )


def inputs():
    """Expose the exact ordered Screen, frozen training index and bank report to auditors."""
    full, index, bank = search.inputs(search.registration(search.STUDY))
    return restrict(full, selected_allocation()), index, bank


def design_for():
    original = search.registration(search.STUDY)
    allocation = selected_allocation()
    probes = sum(a["draws"] for a in allocation)
    return dict(
        release=original["release"],
        pipeline=native.PIPELINE,
        evaluation_baseline=original["evaluation_baseline"],
        baseline_sha256=original["baseline_sha256"],
        allocation_seed=original["allocation_seed"],
        search=search.search_settings(),
        original_design_sha256=digest(search.STUDY / "design.json"),
        archives={d.name: p for d, p in PINS.items()},
        native_replay_manifest=digest(ARCHIVE / "SHA256SUMS"),
        source_sha256={p.name: digest(p) for p in (DRIVER, FEEDBACK, ROOT / "scripts/v37_next_search.py")},
        arms={arm: dict(adapter=None, training_baseline="untuned") for arm in ARMS},
        seeds=list(SEEDS),
        pair_order=[list(ARMS), list(reversed(ARMS)), list(ARMS)],
        allocation=allocation,
        residual_predicates=146,
        human_residual_predicates=146,
        draws_per_seed_arm=probes,
        mutation_slots_per_seed_arm=3 * probes,
        larger_bounds=original["larger_bounds"],
        selection=SELECTION,
        allocation_rule=ALLOCATION,
        feedback="Only the latest neural attempt per input. Success and possible discoveries clear feedback. "
        "Use the exact failed spelling plus a compact failure label. SAT and CanDis labels require "
        "positive verdict evidence. Separate invalid, input, teacher, repeat and unverified labels. "
        "Keep the newest fitting verified pivot, then try feedback alone, then fall back to control. "
        "No dropped examples, truncated attempts, new width, altered token blocking or extra probes.",
        primary="Unique historical misses reached after fresh native adjudication and cardinality stress. "
        "Report paired seed results and parent-cluster intervals. No broad generalization from this selected cohort.",
        covariates="Compare the 146 historical misses with 71 historically reached humans before new sampling. "
        "Overlapping indicators include source >96 tokens, closure, at least two joins, at least two "
        "binders, no eligible BM25 match, no shared alpha-source trigram with either shown demo, "
        "and all of at least three distinct, strictly accepted nonteacher keys recognized by CanDis. "
        "These are descriptive associations. Neither the minimum output length nor rigidity is proved.",
    )


def registration(study=STUDY):
    design = read(study / "design.json")
    require(design == design_for(), "Diagnostic protocol, driver, source or handoff changed")
    search.schedule(design)
    return design


def registry(study, design, publish=False):
    with patch.object(search, "DRIVER", DRIVER):
        return search.registry(study, design, publish=publish)


def check_protocol(study, folder, seed, arm, entry, registry_sha):
    design = read(study / "design.json")
    actual = read(folder / "protocol.json")
    expected = read(search.REFERENCE)
    metadata = actual["model_metadata"]
    expected.update(
        arm=arm,
        seed=seed,
        model_metadata=metadata,
        cohort=146,
        all_residual=146,
        budget=design["draws_per_seed_arm"],
        allocation_sha256=digest(folder / "allocation.json"),
        registered_protocol_sha256=digest(study / "design.json"),
        multiseed_runner_sha256=digest(DRIVER),
        selection=SELECTION,
        allocation=ALLOCATION,
    )
    require(
        actual == expected
        and read(folder / "allocation.json") == design["allocation"]
        and (seed, arm) in search.schedule(design),
        "Wrong arm, inherited handoff, subset or allocation",
    )
    require(
        metadata["feedback_mode"] == arm and metadata["feedback_policy_sha256"] == digest(FEEDBACK),
        "Changed feedback wrapper",
    )
    search.check_model(metadata, entry, registry_sha)


def checked_arm(folder, design):
    p, s, a = (read(folder / f) for f in ("protocol.json", "summary.json", "prompt-audit.json"))
    budget = design["draws_per_seed_arm"]
    require(
        p["arm"] == s["arm"] == a["arm"] == folder.name
        and s["complete"]
        and s["complete_dataset"]
        and a["complete"]
        and a["repeated_bodies"] == 0
        and a["unconditional_first"] == s["inputs"] == 146
        and s["model_draws"] == a["neural_draws"] == budget
        and s["slots"] == 4 * budget
        and s["draws_sha256"] == a["draws_sha256"] == digest(folder / "draws.jsonl.gz")
        and s["protocol_sha256"] == digest(folder / "protocol.json")
        and a["cpu_draws_sha256"] == p["cpu_draws_sha256"],
        "Incomplete diagnostic replay or slot accounting",
    )


def run_one(args, data, entry, registry_sha):
    started = time.monotonic()
    screen, index, bank = data
    folder = args.work / f"seed-{args.seed}" / args.arm
    registration_sha = digest(args.study / "design.json")
    if args.stage == "run":
        require(
            not folder.resolve().is_relative_to(args.study) and not folder.exists(), "Use a fresh work path"
        )
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as tmp:
            raw = Path(tmp) / "raw"
            params = SimpleNamespace(
                condition="frontier",
                exclusion="all-sampled",
                adapter=None,
                base=args.base,
                search_seed=args.seed,
                limit=None,
                output=raw,
                batch_size=8,
            )
            untuned, metadata = search.policy_for(params, index, bank, entry, registry_sha, started)
            policy = FeedbackPolicy(
                untuned.model, untuned.tokenizer, index, True, params.exclusion, args.seed, arm=args.arm
            )
            metadata.update(feedback_policy_sha256=digest(FEEDBACK), feedback_mode=args.arm)
            engine = v37_timeout.guard_frontier(frontier_type(args.seed))
            runtime = residual_search.NativeSearch(
                search.RELEASE, search.CLASSES, search.NORMALIZER, engine, registration_sha, DRIVER
            )
            with patch.object(residual_search, "GPU_DRAWS", sum(screen.budgets.values())):
                residual_search.run_residual(
                    params, policy, screen, metadata, search.INVOKED, runtime=runtime
                )
            # Update only descriptive text and arm name in the legacy writer's receipts.
            named = Path(tmp) / args.arm
            search.name_arm(raw, named, args.arm)
            protocol, summary = read(named / "protocol.json"), read(named / "summary.json")
            protocol.update(selection=SELECTION, allocation=ALLOCATION)
            write_json(named / "protocol.json", protocol)
            summary["protocol_sha256"] = digest(named / "protocol.json")
            write_json(named / "summary.json", summary)
            check_protocol(args.study, named, args.seed, args.arm, entry, registry_sha)
            named.rename(folder)
    else:
        check_protocol(args.study, folder, args.seed, args.arm, entry, registry_sha)
        tokenizer, stops = replay_tokenizer(args.base)
        result = audit_prompts(screen, folder, tokenizer, stops, index, registration_sha)
        path = folder / "prompt-audit.json"
        if path.exists():
            require(read(path) == result, "Prompt replay changed")
        else:
            require(not folder.resolve().is_relative_to(args.study), "Replay to the work tree first")
            write_json(path, result)
        print(result, flush=True)


def series(args, design, entries, registry_sha):
    require(not args.work.is_relative_to(args.study), "Work outside the archive")
    for seed, order in zip(design["seeds"], design["pair_order"], strict=True):
        work = args.work / f"seed-{seed}"
        work.mkdir(parents=True, exist_ok=True)
        for arm in order:
            folder = work / arm
            opts = [
                "--study",
                args.study,
                "--work",
                args.work,
                "--base",
                args.base,
                "--seed",
                seed,
                "--arm",
                arm,
            ]
            for stage, filename in (("run", "summary.json"), ("audit", "prompt-audit.json")):
                if not (folder / filename).exists():
                    log = work / f"{arm}.{stage}-{time.time_ns()}.log"
                    run(DRIVER.name, [stage, *opts], log)
            check_protocol(args.study, folder, seed, arm, entries[arm], registry_sha)
            checked_arm(folder, design)
        check_pair(work)
        target = args.study / work.name
        if not target.exists():
            with TemporaryDirectory(dir=args.study) as tmp:
                part = Path(tmp) / work.name
                for arm in ARMS:
                    (part / arm).mkdir(parents=True)
                    for filename in FILES:
                        shutil.copyfile(work / arm / filename, part / arm / filename)
                    seal(part / arm)
                part.rename(target)
        for arm in ARMS:
            validate(target / arm)
            require(
                all(digest(target / arm / f) == digest(work / arm / f) for f in FILES),
                "Conflicting sealed arm",
            )
        print(f"Sealed matched seed {seed} after raw-prompt, token, batch and width replay", flush=True)


def shape(tree):
    """Resolved operators count binder declarations, including grouped variable lists."""
    counts = Counter()

    def visit(node, depth=1, nesting=0):
        tag = node[0]
        counts["nodes"] += 1
        counts["depth"] = max(depth, counts["depth"])
        counts["joins"] += tag == "JOIN"
        counts["closures"] += tag in {"CLOSURE", "RCLOSURE"}
        counts["binders"] += int(tag.split(":")[1]) if tag.startswith("decl:") else 0
        nesting += int(tag.startswith("qt:"))
        counts["quantifier_depth"] = max(nesting, counts["quantifier_depth"])
        for child in node[1:]:
            visit(child, depth + 1, nesting)

    visit(tree)
    return dict(counts)


def trigrams(text):
    words = [t for t in alpha_key(text).split() if t not in {"(", ")", ",", ":"}]
    return set(zip(words, words[1:], words[2:]))


def history(screen, human):
    """Historical failure evidence only, before either diagnostic arm is sampled."""
    tally = {k: Counter() for k in human}
    keys = defaultdict(lambda: defaultdict(list))
    for folder, pin in PINS.items():
        validate(folder, pin)
        for seed in (7494, 7495, 7496):
            for arm in ("rloo-all", "escape-all"):
                for d in rows(folder / f"seed-{seed}" / arm / "draws.jsonl.gz"):
                    k = d["input_key"]
                    if k not in human or d["stage"] != "model":
                        continue
                    t = tally[k]
                    v = d.get("verification") or {}
                    t.update(
                        neural=1,
                        horizon=int(not d["generation"]["stopped"]),
                        typed=int(d["typed"] is True),
                        sat_counterexamples=int(
                            any(
                                c.get("counterexample") is True and c.get("solver") == "sat4j"
                                for c in [v, *(d.get("scopes4_5") or [])]
                            )
                        ),
                    )
                    n = d["normalized_candidate"]
                    ref = screen.references[k]
                    if (
                        n
                        and n != ref["source"]
                        and n not in ref["teachers"]
                        and v.get("accepted") is True
                        and v.get("status") == "BOUNDED_EQUIVALENT"
                    ):
                        keys[k][n].append(v.get("canonical_equal") is True or bool(v.get("command_rules")))
    for k, t in tally.items():
        require(t["neural"] == 12 * screen.budgets[k], "Incomplete historical prompt opportunities")
        t.update(
            distinct_accepted_keys=len(keys[k]), collapsed_keys=sum(all(vals) for vals in keys[k].values())
        )
    return tally


def flags(item):
    labels = []
    if item["source_tokens"] > HORIZON:
        labels.append("source_over_decode_horizon")
    if item["closures"]:
        labels.append("closure")
    if item["joins"] >= 2:
        labels.append("multiple_joins")
    if item["binders"] >= 2:
        labels.append("multiple_binders")
    if not item["eligible_neighbors"]:
        labels.append("no_bm25_neighbor")
    if item["comparable_trigrams"] and item["shown_demos"] and not item["shared_trigrams"]:
        labels.append("no_shared_source_trigram")
    if item["distinct_accepted_keys"] == item["collapsed_keys"] >= 3:
        labels.append("all_observed_keys_collapsed")
    return labels or ["other"]


def profile(row, records, index, tokenizer, tree, missing):
    features = shape(tree)
    ids, demos, _ = v37_feedback.raw_prompt(row, tokenizer, index)
    ranked = index.ranked_sources(row)
    examples = [e for e in index.select_sources(ranked) if e["example_id"] in demos]
    require([e["example_id"] for e in examples] == demos, "Retrieved examples differ")
    terms = trigrams(row["source"])
    matches = [len(terms & trigrams(e["source"])) for e in examples]

    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    result = dict(
        id=row["id"],
        input_key=row["input_key"],
        group=row["group"],
        historical_status="unreached" if missing else "reached",
        **features,
        **records,
        source_tokens=token_count(row["source"]),
        declaration_tokens=token_count(row["context"]),
        prompt_tokens=len(ids),
        eligible_neighbors=len(ranked),
        shown_demos=len(demos),
        example_ids=demos,
        top_bm25=ranked[0][1] if ranked else 0,
        comparable_trigrams=len(terms),
        shared_trigrams=max(matches, default=0),
    )
    result["flags"] = flags(result)
    return result


def covariates(study, base, design):
    out = study / "covariates"
    require(not out.exists(), "Use a new output directory for fresh covariates")
    registered = dict(
        design_sha256=digest(study / "design.json"),
        selection=design["covariates"],
        historical_archive_sha256=design["archives"],
        model="tokenizer only",
    )
    start = time.monotonic()
    screen, index, _ = search.inputs(search.registration(search.STUDY))
    human = {r["input_key"]: r for r in screen.residual if r["origin"] == "alloy4fun"}
    missing = {r["input_key"] for r in design["allocation"]}
    require(len(human) == 217 and len(missing) == 146 and missing <= set(human), "Bad human strata")
    tokenizer, _ = replay_tokenizer(base)
    native.verify_build(native.CLASSES, native.NORMALIZER, native.RELEASE)
    data, costs = [], []
    with TemporaryDirectory(dir=study) as tmp:
        tmp = Path(tmp)
        part = tmp / "covariates"
        part.mkdir()
        write(part / "design.json", registered)
        prior = history(screen, human)
        with native.term_worker(tmp) as request:
            for key, r in human.items():
                ast = request(id=key, context=r["context"], source=r["source"], candidate=r["source"])[
                    "source"
                ]
                require(ast["sha256"] == screen.references[key]["source_ast"], "Changed source tree")
                data.append(profile(r, prior[key], index, tokenizer, ast["tree"], key in missing))
                costs.append(
                    dict(inputs=len(data), wall_s=time.monotonic() - start, sat_calls=0, cuda_stream_s=0)
                )
        native.publish_rows(part / "per-input.jsonl.gz", data)
        write(part / "resource-curves.json", costs)
        summary = {}
        for label in ("reached", "unreached"):
            cohort = [d for d in data if d["historical_status"] == label]
            means = {
                field: sum(d[field] for d in cohort) / len(cohort)
                for field in (
                    "source_tokens",
                    "nodes",
                    "joins",
                    "closures",
                    "binders",
                    "quantifier_depth",
                    "eligible_neighbors",
                    "top_bm25",
                    "shared_trigrams",
                    "distinct_accepted_keys",
                    "collapsed_keys",
                )
            }
            totals = {
                field: sum(d[field] for d in cohort)
                for field in ("neural", "typed", "horizon", "sat_counterexamples")
            }
            summary[label] = dict(
                inputs=len(cohort),
                means=means,
                prior_draws=totals,
                overlapping_flags=dict(Counter(f for d in cohort for f in d["flags"])),
            )
        write(part / "summary.json", summary)
        seal(part)
        part.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "covariates", "series", "run", "audit", "check"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--work", type=Path, default=ROOT / "build/v3.7-next/diagnostic-feedback")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    args.study, args.work = args.study.resolve(), args.work.resolve()
    for directory in (args.study, args.work):
        require(
            not directory.is_relative_to(ROOT / "evidence") or directory == STUDY,
            "Use the diagnostic study or a fresh working directory outside evidence",
        )
    if args.stage not in ("check", "audit"):
        require(not (args.study / "SHA256SUMS").exists(), "Sealed diagnostic study")
    if args.stage == "prepare":
        args.study.mkdir(parents=True, exist_ok=True)
        if not (args.study / "design.json").exists():
            write(args.study / "design.json", design_for())
    design = registration(args.study)
    data = inputs()
    entries, registry_sha = registry(args.study, design, publish=args.stage == "prepare")
    if args.stage == "prepare":
        print(
            f"Registered {len(data[0].residual)} inputs and {sum(data[0].budgets.values())} probes per arm/seed"
        )
        return
    if args.stage == "check":
        validate(args.study / "covariates")
        require(
            read(args.study / "covariates/design.json")["design_sha256"]
            == digest(args.study / "design.json"),
            "Covariates do not match registration",
        )
        for seed, arm in search.schedule(design):
            folder = args.study / f"seed-{seed}" / arm
            validate(folder)
            check_protocol(args.study, folder, seed, arm, entries[arm], registry_sha)
            checked_arm(folder, design)
        for seed in SEEDS:
            check_pair(args.study / f"seed-{seed}")
        print("Verified six matched diagnostic arm archives")
        return
    if args.base is None:
        parser.error("--base is required")
    args.base = args.base.resolve()
    if args.stage == "covariates":
        covariates(args.study, args.base, design)
    elif args.stage == "series":
        validate(args.study / "covariates")
        require(
            read(args.study / "covariates/design.json")["design_sha256"]
            == digest(args.study / "design.json"),
            "Covariates do not match registration",
        )
        series(args, design, entries, registry_sha)
    else:
        if (args.seed, args.arm) not in search.schedule(design):
            parser.error("Choose a registered --seed and --arm")
        run_one(args, data, entries[args.arm], registry_sha)


if __name__ == "__main__":
    main()
