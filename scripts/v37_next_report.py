"""Render paired tables from a verified archive, preserving per-seed estimates."""

import argparse
from pathlib import Path
from statistics import mean
from collections import Counter

from audit_pivot32 import read, require, rows
from v37_next_compare import DIAGNOSTIC, HARD, UNTUNED, plan, evaluate
from v37_next_native import seal, validate

NAMES = {
    "rloo-all": "Standard RLOO",
    "escape-all": "Escape RLOO",
    "untuned": "Untuned",
    "hard-a": "Hard A",
    "hard-b": "ReST + Hard B",
    "control": "No diagnostics",
    "diagnostic": "Verifier feedback",
}
LABELS = dict(
    human_hits="Human reached",
    human_direct="Human pivots",
    clean="Filtered pairs",
    pairs="Surviving pairs",
    direct="All pivots",
    wall_s="Wall s",
    sat_calls="SAT calls",
    cuda_stream_s="CUDA s",
)
TITLES = {
    UNTUNED: "Untuned control on the v3.7 CPU residual",
    HARD: "Hard-residual learning on v3.7",
    DIAGNOSTIC: "Verifier feedback on previously unreached human predicates",
}


def fmt(x):
    return f"{x:,.1f}" if isinstance(x, float) else f"{x:,}"


def outcome(counts):
    return " | ".join(
        [f"{counts[name]:.2%}" for name in ("typed_rate", "typed_repeat_rate")]
        + [
            fmt(counts[n])
            for n in (
                "pairs",
                "direct",
                "human_hits",
                "human_direct",
                "clean",
                "clean_human_hits",
                "wall_s",
                "sat_calls",
                "cuda_stream_s",
            )
        ]
    )


def training_overlap(study):
    targets = {
        (x["input_key"], x["normalized_candidate"])
        for x in rows(study.parent / "hard-experts/demonstrations.jsonl.gz")
    }
    keys = {k for k, n in targets}
    pattern = None
    credit = read(study / "training-audit/summary.json")
    lines = [
        "",
        "## Training signals",
        "",
        "This post hoc breakdown counts independently replayed, nontrivial training pairs. Demo overlap compares normalized keys under the same training input. It does not test generalization. Arm A saw no demonstrations. Both arms saw the same BM25 examples in RLVR.",
        "",
        "| Arm | Nontrivial credited pairs | Among B demonstrations | Other | Unaccepted with positive raw advantage | After clamping |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("hard-a", "hard-b"):
        train = [
            r
            for r in rows(study / "training" / arm / "training.jsonl.gz")
            if r["stage"] == "rl"
        ]
        signature = [
            tuple(
                r[f]
                for f in ("input_key", "prompt_sha256", "seeds", "bm25_example_ids")
            )
            for r in train
        ]
        if pattern is None:
            pattern = signature
        require(
            len(train) == 706 and signature == pattern,
            "Prompt exposure or seed mismatch",
        )
        wins = {
            (r["input_key"], x["normalized_candidate"])
            for r in train
            for x in r["scores"]
            if x["can_reinforce"] and x["quality"]["nontrivial"]
        }
        require(len(wins) == credit[arm]["nontrivial_keys"], "Credit mismatch")
        before, after = [
            sum(
                not x["verification"]["accepted"] and a > 0
                for r in train
                for x, a in zip(r["scores"], r[field], strict=True)
            )
            for field in ("raw_advantages", "advantages")
        ]
        require(after == 0, "Rejection floor violation")
        lines.append(
            f"| {NAMES[arm]} | {len(wins)} | {len(wins & targets)} | {len(wins - targets)} | {before} | {after} |"
        )
    exposed = len({row[0] for row in pattern} & keys)
    lines += [
        "",
        f"Of the 706 RLVR inputs, {exposed} also had demonstrations for Arm B. A rewrite beyond the shown keys can still instantiate a demonstrated template. See the [expert archive](../hard-experts/) and [training replay](training-audit/summary.json).",
    ]
    return lines


def diagnosis(study):
    profile = read(study / "covariates/summary.json")
    left = profile["unreached"]
    right = profile["reached"]
    require((left["inputs"], right["inputs"]) == (146, 71), "Wrong diagnostic strata")
    lines = [
        "",
        "## Historical difficulty",
        "",
        "The cohorts were fixed by the twelve archived searches. These overlapping indicators describe observed failures. They cannot establish that an input has no further equivalences.",
        "",
        "| Measure | Unreached (146) | Reached (71) |",
        "|---|---:|---:|",
    ]
    for field in (
        "source_tokens",
        "nodes",
        "joins",
        "closures",
        "binders",
        "top_bm25",
        "shared_trigrams",
        "distinct_accepted_keys",
        "collapsed_keys",
    ):
        values = [p["means"][field] for p in (left, right)]
        lines.append(
            f"| Mean {field.replace('_', ' ')} | {values[0]:.2f} | {values[1]:.2f} |"
        )
    for field in ("typed", "horizon", "sat_counterexamples"):
        a, b = [
            p["prior_draws"][field] / p["prior_draws"]["neural"] for p in (left, right)
        ]
        lines.append(
            f"| Prior draw share, {field.replace('_', ' ')} | {a:.2%} | {b:.2%} |"
        )
    for flag in (
        "source_over_decode_horizon",
        "multiple_joins",
        "closure",
        "multiple_binders",
        "no_bm25_neighbor",
        "no_shared_source_trigram",
        "all_observed_keys_collapsed",
    ):
        a, b = [p["overlapping_flags"].get(flag, 0) for p in (left, right)]
        lines.append(f"| Inputs, {flag.replace('_', ' ')} | {a} | {b} |")
    lines += [
        "",
        "A cap hit records generation without EOS. A long source can still have a short rewrite. The collapse flag requires at least three accepted nonteacher keys, all observed as recognized by CanDis.",
        "",
        "## Paired follow-up",
        "",
        "| Seed | Both | Control only | Feedback only | Neither | SAT tags | CanDis tags | Other tags |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    reached = {
        f"{seed}/{arm}": set()
        for seed in (7497, 7498, 7499)
        for arm in ("control", "diagnostic")
    }
    for r in rows(study / "audit/per-input.jsonl.gz"):
        if r.get("human_hits"):
            reached[r["label"]].add(r["input_key"])
    for seed in (7497, 7498, 7499):
        a, b = [reached[f"{seed}/{arm}"] for arm in ("control", "diagnostic")]
        tags = Counter(
            read(study / f"seed-{seed}/diagnostic/prompt-audit.json")["feedback_tags"]
        )
        sat, candis = tags["SAT counterexample"], tags["collapsed by CanDis"]
        lines.append(
            f"| {seed} | {len(a & b)} | {len(a - b)} | {len(b - a)} | {146 - len(a | b)} | {sat} | {candis} | {sum(tags.values()) - sat - candis} |"
        )
    lines += [
        "",
        "Each row compares two fresh searches on the historical misses. A control-only or feedback-only count is specific to a seed. Tags refer to displayed previous neural attempts. Repeated and malformed attempts get separate tags. See [input profiles](covariates/per-input.jsonl.gz) and [design](../../../docs/v37-diagnostic.md).",
    ]
    return lines


def report(study, summary):
    runs, arms, blocks, contrasts = plan(study)
    design = read(study / "design.json")
    wall = design["draws_per_seed_arm"]
    total = 146 if study == DIAGNOSTIC else 217
    d = summary["runs"]
    lines = [
        f"# {TITLES[study]}",
        "",
        design.get("question", ""),
        "",
        f"Each arm used {wall:,} neural draws and {3 * wall:,} symbolic slots per seed. The human denominator is {total}. All counts below require independent replay on the original endpoints.",
        "",
        "## Results by seed",
        "",
        "| Seed | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in max(blocks.values(), key=len):
        for a in arms:
            row = d[f"{s}/{a}"]
            lines.append(f"| {s} | {NAMES[a]} | {outcome(row)} |")
    for name, seeds in blocks.items():
        lines += [
            "",
            f"## {name.capitalize()} seeds {min(seeds)}–{max(seeds)}",
            "",
            "| Mean | Arm | Typed | Repeated among typed | Pairs | Direct | Human reached | Human direct | Filtered | Human reached with filtered pair | Wall s | SAT calls | CUDA s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in arms:
            arows = [d[f"{s}/{a}"] for s in seeds]
            average = {n: float(mean(x[n] for x in arows)) for n in arows[0]}
            lines.append(f"| {len(seeds)} seeds | {NAMES[a]} | {outcome(average)} |")
        lines += [
            "",
            "The table reports the first arm minus the second. Brackets give paired parent-cluster 95% intervals.",
            "",
            "| Comparison | " + " | ".join(LABELS.values()) + " |",
            "|---|" + "---:|" * len(LABELS),
        ]
        for a, b in contrasts:
            estimates = summary["estimates"][name][a + " minus " + b]
            cells = []
            for f in LABELS:
                x = estimates[f]
                lo, hi = x["interval95"]
                cells.append(f"{x['mean']:+,.1f} [{lo:+,.1f}, {hi:+,.1f}]")
            lines.append(f"| {NAMES[a]} minus {NAMES[b]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Counting and uncertainty",
        "",
        "The unit is a distinct normalized candidate on its original input in a single run. A human input counts once if any candidate survives. A pivot is a first promotion directly from the model. Typed repeats are normalized keys already evaluated for the input, including CPU history. Token blocking can still allow a new spelling of an old key.",
        "",
        "All credited spellings require native CanDis v3.7 disagreement, nonteacher status, SAT4J equivalence and nonconstancy at scopes 3–5. Cardinality on either endpoint triggers 8/3, 8/4 and 16/4. A counterexample vetoes that normalized key across arms. Inconclusive keys receive no credit. Descendants are checked directly against the original source.",
        "",
        "The filtered column requires a Z3 proof in the supported fragment and no added artifact on that arm’s first spelling. It counts pairs. A long chain can contribute many pairs and does not imply independent general laws. See the [formal catalog](../escape-families/).",
        "",
        "The bootstrap resamples eligible human parents 10,000 times, keeping their variants, arms and seeds together. Each interval is pointwise, conditional on the fixed checkpoints and seeds. It does not estimate training-run variation. Resource intervals use per-slot charges with fixed startup divided equally over inputs. Wall and CUDA totals include model startup. The search ledger excludes the shared CPU screen, offline verification and any training.",
        "",
        f"Independent replay recorded {summary['incidents']} timeout recoveries. See [incidents](audit/incidents.json), [all estimates](audit/summary.json), [cumulative discovery events](audit/resource-curves.jsonl.gz) and [registration](design.json).",
        "",
        "## Reproduction",
        "",
        "Use the [next-round runner](../../../scripts/v37_next_round.sh) with the pinned model snapshot. Run the following from the repository root with the registered dependencies for a recount without GPU draws.",
        "",
        "```sh",
        f'PYTHONPATH=.:scripts python scripts/v37_next_compare.py "$PWD/evidence/v3.7/{study.name}"',
        "```",
    ]
    if study == HARD:
        lines += [
            "",
            "## Training costs",
            "",
            "| Arm | Updates | Prefit updates | Clamped advantages | Zero-gradient groups | Wall s | SAT calls | CUDA s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for a in ["hard-a", "hard-b"]:
            r = read(study / "training" / a / "report.json")
            require(
                r["updates"] == 706 and r["adapter_sha256"] == summary["adapters"][a],
                "Unregistered weights",
            )
            lines.append(
                f"| {NAMES[a]} | 706 | {r.get('rest_updates', 0)} | {r['clamped']} | {r['zero_gradient_groups']} | {r['elapsed_wall_s']:.1f} | {r['sat_calls']} | {r['cuda_s']:.1f} |"
            )
        lines += training_overlap(study)
        if (study / "recovery/incident.json").exists():
            from v37_higher_order_recovery import fingerprint

            incident = read(study / "recovery/incident.json")
            replay = read(study / "recovery/replay.json")
            prefix = incident["failed_prefix"]
            require(
                replay["verified_prefix"]
                == prefix
                == fingerprint(
                    study / "seed-7499/hard-b/draws.jsonl.gz", prefix["slots"]
                )
                and len(replay["unsupported"]) == 1,
                "Recovery evidence drift",
            )
            lines += [
                "",
                "## Interrupted attempt",
                "",
                "The first attempt at Hard B on 7499 stopped after a canonicalization error led to an unsupported higher-order SAT query. The solver returned no SAT verdict. The full arm was restarted at the same seed, with only that exact fallback classified as typed but unsupported. The slot was charged, with no promotion or replacement draw.",
                "",
                f"All {prefix['slots']:,} saved slots, including {prefix['neural']:,} neural draws, matched on replay. The tables charge the complete rerun. They exclude the discarded partial attempt. See the [incident and deletion ledger](recovery/incident.json), [matched prefix and unsupported output](recovery/replay.json) and [recovery wrapper](../../../scripts/v37_higher_order_recovery.py).",
            ]
    if study == DIAGNOSTIC:
        lines += diagnosis(study)
    return "\n".join(lines) + "\n"


def publish(study):
    summary = evaluate(study, not (study / "audit/SHA256SUMS").exists())
    path = study / "README.md"
    text = report(study, summary)
    if (study / "SHA256SUMS").exists():
        validate(study)
        require(path.read_text() == text, "Results changed")
    else:
        path.write_text(text)
        seal(study)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    publish(parser.parse_args().study.resolve())
