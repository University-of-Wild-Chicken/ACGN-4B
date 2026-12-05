from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from rl.equality_explorer.rewrite_retrieval import content_hash, contextual_key
from rl.equality_explorer.yield_rewrite_retrieval import YieldRewriteIndex
from rl.tests.test_rewrite_retrieval import digest, record, verified


def measured(entry, value):
    return dict(example_id=entry["example_id"], input_key=entry["input_key"],
                pivot_normalized_key=entry["normalized_candidate"], allocation=16,
                draws=16, distinct_verified=value, verified_children=[digest(str(i)) for i in range(value)])


class YieldRetrievalTests(TestCase):
    def setUp(self):
        self.q = record("(some S0)", "query")
        self.anchor = verified(record("(no S0)", "first"))
        self.second = verified(record("(lone S0)", "second"))
        self.next = verified(record("(one S0)", "third"))
        self.tail = verified(record("(S0 in S1)", "tail"))

    def search(self, entries, scores):
        index = YieldRewriteIndex([row for row, _ in entries], [measured(row, y) for row, y in entries])
        with patch.object(index, "ranked_sources", return_value=[(r["input_key"], s) for r, s in scores]):
            return index.search_with_trace(self.q)

    def test_inclusive_relevance_floor_and_unconditional_anchor(self):
        entries = [(self.anchor, 0), (self.second, 1), (self.next, 2), (self.tail, 16)]
        ranks = [(self.anchor, 12), (self.second, 10), (self.next, 7), (self.tail, 6.99)]
        out, trace = self.search(entries, ranks)
        self.assertEqual([e["example_id"] for e in out], [e["example_id"] for e in (self.anchor,self.next)])
        self.assertEqual(trace["selected_yield"], 2)
        self.assertEqual(trace["eligible_examples"], 2)

    def test_all_variants_including_old_in_menu_examples(self):
        alternate = deepcopy(self.second)
        alternate.update(candidate="other rewrite", normalized_candidate=digest("second rewrite"), outside_mutation_menu=False)
        alternate["menu_keys"] = [alternate["normalized_candidate"]]
        alternate["candidate_norm"]["normalized_sha256"] = alternate["normalized_candidate"]
        alternate["example_id"] = content_hash({k:v for k,v in alternate.items() if k != "example_id"})
        ranks = [(self.anchor, 12), (self.second, 10), (self.next, 9)]
        entries = [(self.anchor, 0), (self.second, 2), (self.next, 7)]
        out, trace = self.search(entries + [(alternate,7)], ranks)
        self.assertEqual(out[1]["example_id"], alternate["example_id"])
        self.assertEqual(trace["reference_id"], self.second["example_id"])
        out, trace = self.search([(self.anchor, 0), (self.second, 7), (self.next, 7), (alternate, 7)], ranks)
        self.assertEqual(trace["decision"], "retain_reference")
        self.assertEqual(out[1]["example_id"], self.second["example_id"])

    def test_same_group_or_shape_as_first_and_query_excluded(self):
        group_duplicate = verified(record("(S0 = S1)", self.anchor["group"]))
        shape_duplicate_record = record(self.anchor["source"], "different-group")
        shape_duplicate_record["context"] += " sig S1 {}"
        shape_duplicate_record["input_key"] = contextual_key(shape_duplicate_record)
        shape_duplicate = verified(shape_duplicate_record)
        entries = [(self.anchor, 0), (self.second, 1), (group_duplicate, 8), (shape_duplicate, 15)]
        ranks = [(self.anchor, 12), (self.second, 10), (group_duplicate, 9), (shape_duplicate, 8)]
        out, _ = self.search(entries, ranks)
        self.assertEqual(out[1]["example_id"], self.second["example_id"])
        duplicate_query = verified(record(self.q["source"], "other"))
        query_group = verified(record("(S0 + S1) in S0", self.q["group"]))
        rows = [self.anchor, self.second, duplicate_query, query_group]
        index = YieldRewriteIndex(rows, [measured(r,16 if r in (duplicate_query,query_group) else 0) for r in rows])
        self.assertTrue({r["example_id"] for r in index.search(self.q)}.isdisjoint(
            {duplicate_query["example_id"], query_group["example_id"]}))

    def test_missing_duplicate_wrong_identity_and_invalid_score_rejected(self):
        rows = [self.anchor]
        val = measured(self.anchor, 1)
        for data in ([], [val,val], [dict(val, input_key="stale")], [dict(val, allocation=8)],
                     [dict(val, draws=0)], [dict(val, distinct_verified=True)],
                     [dict(val, verified_children=[self.anchor["normalized_candidate"]])]):
            with self.assertRaises(ValueError):
                YieldRewriteIndex(rows, data)
