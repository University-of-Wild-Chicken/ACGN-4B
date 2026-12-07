from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multiseed_ledger import check_neural, check_symbolic, derive
from multiseed_verify import HIST_7493, sensitivity


class MultiSeedAdjudication(unittest.TestCase):
    def test_fresh_pool_and_historical_sensitivity_remain_distinct(self):
        def pair(key, traces, status):
            return dict(
                input_key="k",
                normalized_candidate=key,
                pooled_stress=status,
                arms={
                    label: {"credited_surface_stress": outcome}
                    for label, outcome in traces.items()
                },
            )

        early, later = "7494/rloo-all", "7496/escape-all"
        passed, bad, none = (
            "passed_all_stress_bounds",
            "counterexample",
            "outside_selection",
        )
        mixed = pair("a", {early: passed, later: bad}, bad)
        surviving_descendant = pair("b", {early: none}, none)
        historical_only = pair("c", {early: passed}, passed)
        other_historical = pair("d", {early: none}, none)
        results = sensitivity(
            [mixed, surviving_descendant, historical_only, other_historical],
            {"k": {"origin": "alloy4fun"}, "unreached": {"origin": "synthetic"}},
            {("k", "c"): [dict(file=HIST_7493)], ("k", "d"): [dict(file="other")]},
        )
        self.assertEqual(mixed["within_seed_stress"], {"7494": passed, "7496": bad})
        self.assertTrue(historical_only["prior_7493_counterexample"])
        self.assertFalse(other_historical["prior_7493_counterexample"])
        self.assertEqual(
            [
                results[early][f]["all"]["discoveries"]
                for f in ("within_seed", "pooled", "with_7493", "with_all_prior")
            ],
            [4, 3, 2, 1],
        )
        self.assertEqual(results[early]["pooled"]["alloy4fun"]["extra_lost_inputs"], 0)
        self.assertEqual(results[later]["pooled"]["all"]["discoveries"], 0)

    def test_real_symbolic_stage_labels_use_original_relative_slots(self):
        common = dict(
            input_key="k",
            ordinal=74,
            model_ordinal=None,
            seed=derive(7495, "frontier-distinct-v1", "k", 74),
        )
        check_symbolic(
            {**common, "stage": "pivot", "parent_slot": 65, "eligible_before_draw": 4},
            7495,
        )
        check_symbolic(
            {**common, "stage": "root", "parent_slot": 0, "eligible_before_draw": 1},
            7495,
        )
        check_symbolic(
            {
                **common,
                "stage": "exhausted",
                "parent_slot": None,
                "eligible_before_draw": 0,
            },
            7495,
        )
        with self.assertRaises(ValueError):
            check_symbolic(
                {
                    **common,
                    "stage": "pivot",
                    "parent_slot": 0,
                    "eligible_before_draw": 1,
                },
                7495,
            )

    def test_all_mask_covers_real_token_bodies_and_search_seed_changed(self):
        k = "966626a1ed800dbc0d8cae3e9819e5b50c9a0e848e16964d8d029f61b51a6ca2"
        self.assertEqual(derive(7493, "frontier-bm25-v1", k, 1), 7163331233853248697)
        self.assertNotEqual(
            derive(7494, "frontier-bm25-v1", k, 1),
            derive(7495, "frontier-bm25-v1", k, 1),
        )

        def draw(i, old, body):
            from hashlib import sha256
            import json

            s = derive(7494, "frontier-bm25-v1", k, i)
            h = sha256(
                json.dumps(
                    sorted((j,) for j in range(8, 8 + len(old))), separators=(",", ":")
                ).encode()
            ).hexdigest()
            return dict(
                input_key=k,
                seed=s,
                ordinal=32 + i,
                model_ordinal=i,
                generation=dict(
                    seed=s,
                    model_ordinal=i,
                    token_ids=[body, 1000],
                    stopped=True,
                    blocked_token_sequences=len(old),
                    sampled_source_slots=old,
                    mask_sources=[],
                    blocked_tokens_sha256=h,
                ),
            )

        meta = {"eos_ids": [1000], "horizon": 96}
        history = {}
        tally = Counter()
        check_neural(draw(1, [], 8), 7494, meta, tally, history)
        check_neural(draw(2, [33], 9), 7494, meta, tally, history)
        for invalid in (draw(3, [33, 34], 8), draw(3, [], 10)):
            with self.assertRaises((ValueError, AssertionError)):
                check_neural(invalid, 7494, meta, tally.copy(), history.copy())


if __name__ == "__main__":
    unittest.main()
