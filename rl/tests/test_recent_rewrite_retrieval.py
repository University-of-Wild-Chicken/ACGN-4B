from unittest import TestCase
from unittest.mock import patch

from rl.equality_explorer.recent_rewrite_retrieval import RecentRewriteIndex, operator_windows
from rl.tests.test_rewrite_retrieval import record, verified


class RecentRewriteTests(TestCase):
    def setUp(self):
        self.query = record("((S5 in S7) and (no S2))", "query")
        self.anchor = verified(record("((S0 in S1) or (no S1))", "anchor"))
        self.second = verified(record("((S0 in S1) implies (no S1))", "second"))
        self.fresh = verified(record("((S2 in S5) and (one S4))", "recent"))
        self.unrelated = verified(record("((all V2 : S0 | lone V2))", "irrelevant"))
        self.old = [self.anchor, self.second]
        self.index = RecentRewriteIndex([*self.old, self.fresh, self.unrelated], self.old)

    def ranked_search(self, *entries):
        ranks = [(example["input_key"], score) for example, score in entries]
        with patch.object(self.index, "ranked_sources", return_value=ranks):
            return self.index.search_with_trace(self.query)

    def test_source_score_floor_and_changed_fragment_both_required(self):
        out, trace = self.ranked_search((self.anchor,10), (self.second,9), (self.unrelated,8), (self.fresh,7))
        self.assertEqual(trace["decision"], "selected_new_rewrite")
        self.assertEqual([e["example_id"] for e in out], [self.anchor["example_id"],self.fresh["example_id"]])
        self.assertIn("S in S", trace["matched_windows"])
        out, trace = self.ranked_search((self.anchor,10), (self.second,9), (self.unrelated,8), (self.fresh,6))
        self.assertEqual([e["example_id"] for e in out], [e["example_id"] for e in self.old])
        self.assertEqual(trace["decision"], "no_qualifying_new_rewrite")

    def test_new_anchor_and_shape_or_group_exclusions(self):
        out, trace = self.ranked_search((self.fresh,10), (self.second,9), (self.unrelated,8))
        self.assertEqual(trace["decision"], "new_outside_anchor")
        self.assertEqual(out[1]["example_id"], self.second["example_id"])
        query = record("((S84 in S61) and (one S3))", "query")
        self.assertNotIn(self.fresh["example_id"], [e["example_id"] for e in self.index.search(query)])
        same_group = dict(self.query, group=self.fresh["group"])
        self.assertNotIn(self.fresh["example_id"], [e["example_id"] for e in self.index.search(same_group)])

    def test_operator_window_alpha_invariance_and_growth_monotonicity(self):
        orig = operator_windows("((S1 in S2) and (some (S1 . F0)))")
        renamed = operator_windows("((S7 in S8) and (some (S7 . F5)))")
        self.assertEqual(orig, renamed)
        self.assertIn(("S","in","S"),orig)
        with self.assertRaisesRegex(ValueError, "lost previously verified pairs"):
            RecentRewriteIndex([self.fresh], self.old)
