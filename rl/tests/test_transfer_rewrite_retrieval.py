from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from rl.equality_explorer.transfer_rewrite_retrieval import TransferYieldIndex, ranked_examples
from rl.tests.test_rewrite_retrieval import digest, record, verified


def measure(entry, values):
    return dict(example_id=entry["example_id"], input_key=entry["input_key"],
                pivot_normalized_key=entry["normalized_candidate"], distinct_verified=sum(values),
                trials=[dict(input_key=digest(f"trial {i}"), usable_pivots=int(value>0),
                             distinct_verified=value, verified_children=[digest(str(j)) for j in range(value)])
                        for i,value in enumerate(values)])


class TransferRetrievalTests(TestCase):
    def setUp(self):
        self.bank = [verified(record(source, group)) for source,group in
                     (("(no S0)", "a"), ("(one S0)", "b"), ("(some S0)", "c"))]
        self.query = record("(lone S0)", "query")

    def test_sums_all_cross_target_trials_keeps_zero_yields_and_same_anchor(self):
        rows = [measure(entry, counts) for entry,counts in zip(self.bank, ([0,0,0,0], [0,1,1,0], [0,0,3,0]))]
        installed = TransferYieldIndex(self.bank, rows)
        with patch.object(installed, "ranked_sources", return_value=[(entry["input_key"],score) for entry,score in
                                                                       zip(self.bank, [12,10,7])]):
            selected, trace = installed.search_with_trace(self.query)
        self.assertEqual([r["example_id"] for r in selected], [self.bank[i]["example_id"] for i in (0,2)])
        self.assertEqual(trace["selected_yield"], 3)
        ranking=list(ranked_examples(self.bank,rows))
        self.assertEqual([r["distinct_verified_descendants"] for r in ranking],[3,2,0])
        self.assertEqual([r["trials_with_usable_pivot"] for r in ranking],[1,2,0])
        self.assertTrue(all(row["trial_count"]==4 for row in ranking))

    def test_excludes_self_and_duplicate_targets_and_invalid_credits(self):
        entry=self.bank[0]
        good=measure(entry, [1,0,0,0])
        edits=[(0,"input_key", entry["input_key"]), (0,"input_key",good["trials"][1]["input_key"]),
               (0,"usable_pivots", 0), (0,"verified_children",["bad"]), (1,"distinct_verified", 2),
               (1,"usable_pivots", True)]
        for i,field,value in edits:
            row=deepcopy(good)
            row["trials"][i][field]=value
            with self.assertRaises(ValueError):
                TransferYieldIndex([entry],[row])
        for row in [dict(good,trials=good["trials"][:-1]), dict(good,distinct_verified=0)]:
            with self.assertRaises(ValueError):
                TransferYieldIndex([entry],[row])

    def test_one_child_on_two_targets_counts_twice_but_duplicate_within_trial_rejected(self):
        entry=self.bank[0]
        row=measure(entry,[1,1,0,0])
        self.assertEqual(TransferYieldIndex([entry],[row]).yields[entry["example_id"]],2)
        t=row["trials"][0]
        t["verified_children"]*=2
        t["distinct_verified"]=2
        row["distinct_verified"]=3
        with self.assertRaises(ValueError):
            TransferYieldIndex([entry],[row])
