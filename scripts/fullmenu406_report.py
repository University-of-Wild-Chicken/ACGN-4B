"""Count registered discoveries and stress-test outcomes on the same 406 inputs in every arm."""

from collections import Counter
from itertools import combinations

from audit_pivot32 import require

ORIGINS = ("all", "alloy4fun", "synthetic")
PHASES = (
    "registered",
    "after_observed_counterexamples",
    "after_excluding_inconclusive_selected",
    "passed_all_stress_bounds_on_every_credited_surface",
)


def ratio(n, d):
    return n / d if d else None


def outcome_labels(vals):
    if "counterexample" in vals:
        return "counterexample"
    if "inconclusive" in vals:
        return "inconclusive"
    if all(v == "passed_all_stress_bounds" for v in vals):
        return "passed_all_stress_bounds"
    if "passed_all_stress_bounds" in vals:
        return "mixed_selected_and_unselected"
    return "outside_selection"


def select_phases(outcome):
    keep = ["registered"]
    if outcome != "counterexample":
        keep.append("after_observed_counterexamples")
        if outcome != "inconclusive":
            keep.append("after_excluding_inconclusive_selected")
            if outcome == "passed_all_stress_bounds":
                keep.append("passed_all_stress_bounds_on_every_credited_surface")
    return keep


def metrics(inputs, pairs, arm, pair_rows):
    reached = {k for k, n in pairs}
    neural = {p for p in pairs if pair_rows[p]["arms"][arm]["stage"] == "model"}
    outside = {p for p in pairs if pair_rows[p]["outside_full_root_menu"]}
    return dict(
        inputs=len(inputs),
        discoveries=len(pairs),
        hit_inputs=len(reached),
        coverage=ratio(len(reached), len(inputs)),
        uncovered_inputs=len(inputs - reached),
        model_discoveries=len(neural),
        mutation_discoveries=len(pairs - neural),
        model_hit_inputs=len({k for k, n in neural}),
        mutation_hit_inputs=len({k for k, n in pairs - neural}),
        outside_full_root_menu=len(outside),
        neural_outside_full_root_menu=len(neural & outside),
    )


def paired_counts(left, right):
    def one(a, b):
        return dict(
            left_only=len(a - b),
            shared=len(a & b),
            right_only=len(b - a),
            delta=len(b) - len(a),
        )

    return dict(
        normalized_pairs=one(left, right),
        inputs=one({k for k, n in left}, {k for k, n in right}),
    )


def make_report(inputs, claims, stress, budgets, support, arms, tests):
    keys = {
        o: {k for k, r in inputs.items() if o == "all" or o == r["origin"]}
        for o in ORIGINS
    }
    require(
        len(keys["all"]) == 406
        and len(keys["alloy4fun"]) == 216
        and len(keys["synthetic"]) == 190,
        "Wrong origin denominators",
    )
    pairs = {}
    for (k, n), methods in sorted(claims.items()):
        spellings = sorted({trace["candidate"] for trace in methods.values()})
        verdicts = [stress[k, text]["outcome"] for text in spellings]
        pairs[k, n] = dict(
            input_key=k,
            id=inputs[k]["id"],
            origin=inputs[k]["origin"],
            normalized_candidate=n,
            outside_full_root_menu=n not in support[k],
            pooled_stress=outcome_labels(verdicts),
            distinct_credited_spellings=len(spellings),
            arms={},
        )
    for (k, n), methods in claims.items():
        for arm, trace in methods.items():
            ancestors = trace["ancestors"]
            flagged = [
                item["slot"]
                for item in ancestors
                if pairs[k, item["normalized_candidate"]]["pooled_stress"]
                == "counterexample"
            ]
            neurals = [item for item in ancestors if item["stage"] == "model"]
            pairs[k, n]["arms"][arm] = dict(
                **trace,
                credited_surface_stress=stress[k, trace["candidate"]]["outcome"],
                refuted_ancestor_slots=flagged,
                first_neural_ancestor=neurals[0] if neurals else None,
                closest_neural_ancestor=neurals[-1] if neurals else None,
            )
    phase_pairs = {phase: {a: set() for a in arms} for phase in PHASES}
    for pair, r in pairs.items():
        for phase in select_phases(r["pooled_stress"]):
            for a in r["arms"]:
                phase_pairs[phase][a].add(pair)
    summaries = {a: {} for a in arms}
    comparisons = {}
    for phase in PHASES:
        selected = phase_pairs[phase]
        for a in arms:
            summaries[a][phase] = {
                o: metrics(ks, {p for p in selected[a] if p[0] in ks}, a, pairs)
                for o, ks in keys.items()
            }
        comparisons[phase] = {}
        for left, right in combinations(arms, 2):
            comparisons[phase][f"{right}_minus_{left}"] = {
                o: paired_counts(
                    {p for p in selected[left] if p[0] in ks},
                    {p for p in selected[right] if p[0] in ks},
                )
                for o, ks in keys.items()
            }
    per_input = []
    for k, r in sorted(inputs.items()):
        details = {}
        for a in arms:
            phase_counts = {
                phase: sum(i == k for i, n in phase_pairs[phase][a]) for phase in PHASES
            }
            on_input = [pairs[i, n] for i, n in phase_pairs["registered"][a] if i == k]
            outcomes = Counter(
                row["arms"][a]["credited_surface_stress"] for row in on_input
            )
            t = budgets[a][k]
            details[a] = dict(
                stress_targeted_surfaces=len(on_input) - outcomes["outside_selection"],
                stress_untargeted_surfaces=outcomes["outside_selection"],
                stress_surface_counterexamples=outcomes["counterexample"],
                stress_inconclusive_surfaces=outcomes["inconclusive"],
                survivors_with_refuted_ancestor=sum(
                    row["pooled_stress"] != "counterexample"
                    and bool(row["arms"][a]["refuted_ancestor_slots"])
                    for row in on_input
                ),
                slots=t["slots"],
                neural_draws=t["neural_draws"],
                neural_typed=t["neural_typed"],
                neural_typed_repeats=t["neural_typed_repeats"],
                exact_neural_body_repeats=t["exact_neural_body_repeats"],
                **phase_counts,
            )
        per_input.append(
            dict(
                input_key=k,
                id=r["id"],
                origin=r["origin"],
                group=r["group"],
                context=r["context"],
                source=r["source"],
                arms=details,
            )
        )
    for a in arms:
        stress_stats = {}
        summary_ancestry = {}
        search = {}
        for origin, ks in keys.items():
            pair_set = {p for p in phase_pairs["registered"][a] if p[0] in ks}
            surface_records = [
                stress[k, pairs[k, n]["arms"][a]["candidate"]]
                for k, n in sorted(pair_set)
            ]
            local_outcomes = Counter(e["outcome"] for e in surface_records)
            pooled = Counter(pairs[p]["pooled_stress"] for p in pair_set)
            grid = {}
            for j, (scope, width) in enumerate(tests):
                statuses = Counter(
                    e["checks"][j] for e in surface_records if e["checks"]
                )
                grid[f"{scope}/{width}"] = dict(
                    attempted=sum(statuses.values()),
                    sat_counterexample=statuses["counterexample"],
                    unsat=statuses["unsat"],
                    timeout=statuses["timeout"],
                    worker_failure=statuses["worker_failure"],
                )
            stress_stats[origin] = dict(
                credited_surfaces=len(surface_records),
                outside_selection=local_outcomes["outside_selection"],
                targeted_surfaces=len(surface_records)
                - local_outcomes["outside_selection"],
                passed_all_stress_bounds=local_outcomes["passed_all_stress_bounds"],
                counterexample_surfaces=local_outcomes["counterexample"],
                inconclusive_surfaces=local_outcomes["inconclusive"],
                by_scope_bitwidth=grid,
                normalized_pairs=dict(pooled),
                surface_pooled_status_disagreements=sum(
                    pairs[k, n]["arms"][a]["credited_surface_stress"]
                    != pairs[k, n]["pooled_stress"]
                    for k, n in pair_set
                ),
            )
            descendant = {
                p for p in pair_set if pairs[p]["arms"][a]["refuted_ancestor_slots"]
            }
            surviving = phase_pairs["after_observed_counterexamples"][a] & pair_set
            summary_ancestry[origin] = dict(
                with_refuted_ancestor=len(descendant),
                independently_surviving_with_refuted_ancestor=len(
                    descendant & surviving
                ),
                survivors_without_refuted_ancestor=len(surviving - descendant),
                hit_inputs_without_refuted_ancestor=len(
                    {k for k, n in surviving - descendant}
                ),
            )
            t = sum((budgets[a][k] for k in ks), Counter())
            search[origin] = dict(
                slots=t["slots"],
                neural_draws=t["neural_draws"],
                neural_typed=t["neural_typed"],
                exact_neural_body_repeats=t["exact_neural_body_repeats"],
                exact_neural_body_repeat_rate=ratio(
                    t["exact_neural_body_repeats"], t["neural_draws"]
                ),
                normalized_repeats_among_typed_neural=t["neural_typed_repeats"],
                typed_neural_rate=ratio(t["neural_typed"], t["neural_draws"]),
                typed_neural_repeat_rate=ratio(
                    t["neural_typed_repeats"], t["neural_typed"]
                ),
            )
        summaries[a].update(
            stress=stress_stats, ancestry=summary_ancestry, search=search
        )
    return (
        list(pairs.values()),
        per_input,
        dict(
            population={o: len(ks) for o, ks in keys.items()},
            arms=summaries,
            paired=comparisons,
            distinct_normalized_pairs_all_arms=len(pairs),
            interpretation=dict(
                registered="Normalized input–candidate pairs on their original predicates, bounded at scopes 3, 4 and 5.",
                after_observed_counterexamples="Remove a normalized pair across all arms when at least one credited spelling has a larger-scope counterexample. Untested pairs and inconclusive selected pairs remain.",
                after_excluding_inconclusive_selected="Also exclude selected pairs with a timeout or failed worker unless a counterexample already removed them. Pairs outside the AST selection remain.",
                passed_all_stress_bounds_on_every_credited_surface="Only positive pairs for which every credited exact spelling received UNSAT at all three larger-scope queries.",
                ancestry="Ancestors are earlier, promoted, original-relative discoveries on the same trajectory. An independently surviving child can descend from a refuted parent. Ancestry counts describe recorded paths.",
            ),
        ),
    )
