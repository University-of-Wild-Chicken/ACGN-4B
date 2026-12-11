import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from v37_trained_stats import paired_design, replay_pairs
from v37_training_audit import qualify_pair


class TrainedComparisonTests(TestCase):
    def test_counterexample_from_another_training_release_removes_only_matching_input_key(
        self,
    ):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audit").mkdir()
            original = {
                "normalized_candidate": "same-normalized-form",
                "pooled_stress": "outside_selection",
                "arms": {"7494/rloo-all": {"candidate": "surface", "stage": "pivot"}},
            }
            with gzip.open(root / "audit/pairs.jsonl.gz", "wt") as stream:
                for k in ("one", "two"):
                    stream.write(json.dumps({**original, "input_key": k}) + "\n")
            runs, removed = replay_pairs(root, {("one", "same-normalized-form")})
        self.assertEqual(removed["7494/rloo-all"], 1)
        self.assertEqual(set(runs["rloo-all"][7494]), {("two", "same-normalized-form")})

    def test_human_coverage_counts_each_predicate_once_per_seed(self):
        seeds = (7494, 7495, 7496)
        new = {s: {("human", i): None for i in range(5)} for s in seeds}
        old = {s: {("generated", 1): None} for s in seeds}
        contrast = paired_design(
            old, new, {"human", "generated"}, {"human"}, [["human", "generated"]]
        )
        self.assertEqual(contrast["human_hits"]["mean_difference"], 1)
        self.assertEqual(contrast["rewrites"]["mean_difference"], 4)
        self.assertEqual(contrast["rewrites"]["interval95"], [4, 4])

    def test_different_zero_initialized_a_factors_violate_the_matched_start(self):
        shared = {
            "first_group": {"seed": 123},
            "native_replayed": True,
            "base_revision": "snapshot",
            "ordered_inputs_sha256": "inputs",
        }
        with patch(
            "v37_training_audit.read",
            side_effect=[
                dict(shared, initial={"all_B_zero": True, "sha256": "a"}),
                dict(shared, initial={"all_B_zero": True, "sha256": "b"}),
            ],
        ):
            with self.assertRaisesRegex(ValueError, "shared untuned initial state"):
                qualify_pair(Path("/unused"))
