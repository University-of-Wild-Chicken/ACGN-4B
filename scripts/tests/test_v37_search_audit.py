from collections import Counter
from unittest import TestCase

from v37_search_audit import ALL_ARMS, allocation, neural_slots, summarize


class ReleaseRecountTests(TestCase):
    def test_allocation_rebalances_on_changed_residual_and_keeps_paired_rounds(self):
        keys = list(map(str, range(409)))
        assigned = allocation(keys)
        common, extra = divmod(5192, len(keys))
        self.assertEqual(assigned, allocation(reversed(keys)))
        self.assertEqual(
            Counter(assigned.values()), {common: 409 - extra, common + 1: extra}
        )
        for n in set(assigned.values()):
            slots = neural_slots(n, common)
            self.assertEqual(len(slots), n * 4)
            self.assertEqual(sum(slots), n)
            self.assertEqual(slots[:40], [True, True, *([False] * 6)] * 5)
            self.assertEqual(slots[40:], [True, False, False, False] * (n - 10))

    def test_witness_on_one_seed_excludes_alias_but_retains_independently_checked_child(
        self,
    ):
        first, other = "7494/rloo-all", "7496/escape-all"
        cases = {"h": {"id": "one human case", "origin": "alloy4fun"}}
        support = {"h": set()}
        counts = {
            a: {"h": Counter(neural_draws=2, neural_typed=1, slots=8)} for a in ALL_ARMS
        }
        claims = {
            ("h", "root"): {
                first: {"candidate": "alias", "stage": "model", "ancestors": []},
                other: {
                    "candidate": "counterexample surface",
                    "stage": "model",
                    "ancestors": [],
                },
            },
            ("h", "child"): {
                first: {
                    "candidate": "native survivor",
                    "stage": "pivot",
                    "ancestors": [{"slot": 33, "normalized_candidate": "root"}],
                }
            },
        }
        stress = {
            ("h", s): {"outcome": o}
            for s, o in [
                ("alias", "outside_selection"),
                ("counterexample surface", "counterexample"),
                ("native survivor", "passed_all_stress_bounds"),
            ]
        }
        pairs, _, summary = summarize(cases, claims, stress, counts, support)
        metric = "after_observed_counterexamples"
        self.assertEqual(summary["arms"][first][metric]["all"]["discoveries"], 1)
        self.assertEqual(summary["arms"][other][metric]["alloy4fun"]["hit_inputs"], 0)
        child = next(r for r in pairs if r["normalized_candidate"] == "child")
        self.assertEqual(child["arms"][first]["refuted_ancestor_slots"], [33])
