import unittest

from v37_control_novelty import classifications, panel, strict_quality, intervals
from v37_next_compare import FRESH
from collections import Counter, defaultdict


class StrictOverlap(unittest.TestCase):
    def flags(self, **options):
        defaults = dict(
            direct=True,
            nontrivial=True,
            strict=True,
            verified=set(),
            actual=set(),
            possible=set(),
            original=set(),
        )
        return classifications(("a", "k"), **(defaults | options))

    def test_unscored_or_impossible_pivot_is_conservatively_excluded(self):
        self.assertFalse(self.flags(possible={("a", "k")})["outside_support"])
        self.assertFalse(self.flags(actual={("a", "k")})["outside_support"])
        self.assertFalse(self.flags(original={("a", "k")})["outside_support"])
        self.assertTrue(self.flags(actual={("b", "k")})["strict_direct_outside"])

    def test_direct_and_descendant_are_disjoint_per_run(self):
        result = self.flags(direct=False)
        self.assertTrue(result["strict_descendant_outside"])
        self.assertFalse(result["strict_direct_outside"])

    def test_quality_is_additional(self):
        self.assertTrue(self.flags(strict=False)["filtered_outside"])
        self.assertFalse(self.flags(strict=False)["strict_outside"])
        with self.assertRaises(ValueError):
            self.flags(nontrivial=False)

    def test_nested_boolean_wrap(self):
        source = ["IN", ["x"], ["y"]]
        self.assertFalse(strict_quality(source, ["IFF", ["B"], ["IFF", ["B"], source]]))

    def test_inputs_deduplicated_per_key(self):
        result = panel({("a", "k"), ("a", "m"), ("b", "k"), ("c", "x")}, {"a", "b"}, {"a"})
        self.assertEqual(
            result,
            dict(pairs=4, inputs=3, human_inputs=2, human_pairs=3, beyond_hits=2, human_beyond_hits=1),
        )

    def test_constant_paired_contrast(self):
        from unittest.mock import patch

        groups = {True: [["a"], ["b"]], False: [["a", "a2"], ["b"]]}
        table = {f"{s}/{a}": defaultdict(Counter) for a in ["one", "two"] for s in FRESH}
        for s in FRESH:
            table[f"{s}/one"]["a2"]["filtered"] = 1
            table[f"{s}/one"]["b"]["filtered"] = 1
        with patch("v37_control_novelty.groups_for", return_value=groups):
            out = intervals(None, table, ["one", "two"], [("one", "two")])
        self.assertEqual(out["one minus two"]["filtered"]["paired95"], [2, 2])


class Recount(unittest.TestCase):
    def test_timed_pairs_use_json_representation(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from audit_pivot32 import rows, canonical
        from v37_audit_native import publish_rows

        trace = [{"slots": [(7, (3, 2, 1))], "wall_s": [(3.05, (3, 2, 1))]}]
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "resource-curves.jsonl.gz"
            publish_rows(path, trace)
            readback = list(rows(path))
        self.assertEqual(canonical(readback), canonical(trace))
        readback[0]["wall_s"][0][0] += 0.1
        self.assertNotEqual(canonical(readback), canonical(trace))

    def test_distinct_output_digest_per_parent(self):
        from v37_control_forms import get_panel

        data = [
            dict(
                input_key=k,
                normalized_candidate=n,
                stage=stage,
                label="7497/hard-b",
                canonical="same",
                different_support_form=success,
                different_verified_form=True,
            )
            for k, n, stage, success in [
                ("a", "x", "model", True),
                ("a", "y", "mutation", True),
                ("b", "z", "mutation", True),
                ("c", "t", "model", False),
            ]
        ]
        _, group = get_panel(data, ["hard-b"], {"a", "c"})
        eligible = group["hard-b"]["support"]
        self.assertEqual(eligible["normalized"]["unique"], 3)
        self.assertEqual(eligible["canonical"]["unique"], 2)
        self.assertEqual(eligible["direct_canonical"]["unique"], 1)
        self.assertEqual(eligible["descendants_only"]["unique"], 1)
        self.assertEqual(eligible["canonical"]["human_inputs"], 1)
