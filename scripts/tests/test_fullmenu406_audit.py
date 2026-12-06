"""The pooled normalized-pair filter and trajectory credit must preserve their distinct units."""

from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fullmenu406_report import make_report


class StressAttribution(unittest.TestCase):
    def test_alias_refutation_ancestors_and_inconclusive_denominators(self):
        origins = ["alloy4fun"] * 216 + ["synthetic"] * 190
        inputs = {
            str(i): dict(
                id=str(i),
                origin=o,
                group="example",
                context="sig S0 {}",
                source="some S0",
            )
            for i, o in enumerate(origins)
        }
        arms = ("left", "right")
        budgets = {
            a: {k: Counter(slots=48, neural_draws=12) for k in inputs} for a in arms
        }

        def trace(slot, surface, stage, ancestors):
            return dict(
                slot=slot,
                residual_slot=slot - 32,
                stage=stage,
                candidate=surface,
                parent_slot=ancestors[-1]["slot"] if ancestors else 0,
                parent_key=(
                    ancestors[-1]["normalized_candidate"] if ancestors else "source"
                ),
                ancestors=ancestors,
            )

        claims = {
            ("0", "bad"): {
                "left": trace(33, "arithmetic", "model", []),
                "right": trace(33, "alias", "model", []),
            },
            ("0", "good"): {
                "left": trace(
                    36,
                    "child",
                    "pivot",
                    [dict(slot=33, normalized_candidate="bad", stage="model")],
                )
            },
            ("216", "unknown"): {"right": trace(33, "pending", "model", [])},
            ("217", "pass"): {"left": trace(33, "accepted", "model", [])},
        }
        stress = {
            ("0", "arithmetic"): dict(
                outcome="counterexample",
                checks=["counterexample", "unsat", "counterexample"],
            ),
            ("0", "alias"): dict(outcome="outside_selection", checks=[]),
            ("0", "child"): dict(outcome="outside_selection", checks=[]),
            ("216", "pending"): dict(
                outcome="inconclusive", checks=["timeout", "unsat", "unsat"]
            ),
            ("217", "accepted"): dict(
                outcome="passed_all_stress_bounds", checks=["unsat"] * 3
            ),
        }
        pair_rows, per_input, summ = make_report(
            inputs,
            claims,
            stress,
            budgets,
            {k: set() for k in inputs},
            arms,
            [(8, 3), (8, 4), (16, 4)],
        )
        self.assertEqual(len(per_input), 406)
        left, right = (summ["arms"][a] for a in arms)
        self.assertEqual(right["registered"]["all"]["hit_inputs"], 2)
        self.assertEqual(
            right["after_observed_counterexamples"]["all"]["hit_inputs"], 1
        )
        self.assertEqual(
            right["after_observed_counterexamples"]["alloy4fun"]["hit_inputs"], 0
        )
        self.assertEqual(
            right["after_excluding_inconclusive_selected"]["all"]["hit_inputs"], 0
        )
        self.assertEqual(
            left["after_observed_counterexamples"]["alloy4fun"]["uncovered_inputs"], 215
        )
        self.assertEqual(
            left["passed_all_stress_bounds_on_every_credited_surface"]["all"][
                "discoveries"
            ],
            1,
        )
        self.assertEqual(right["stress"]["all"]["targeted_surfaces"], 1)
        self.assertEqual(
            right["stress"]["all"]["surface_pooled_status_disagreements"], 1
        )
        self.assertEqual(
            right["stress"]["all"]["by_scope_bitwidth"]["8/3"]["timeout"], 1
        )
        self.assertEqual(
            left["ancestry"]["all"]["independently_surviving_with_refuted_ancestor"], 1
        )
        self.assertEqual(
            next(r for r in pair_rows if r["normalized_candidate"] == "good")["arms"][
                "left"
            ]["refuted_ancestor_slots"],
            [33],
        )
        self.assertEqual(
            summ["paired"]["after_observed_counterexamples"]["right_minus_left"]["all"][
                "normalized_pairs"
            ]["delta"],
            -1,
        )


if __name__ == "__main__":
    unittest.main()
