"""Regression tests for exclusion across parents, unsupported syntax, and neural provenance."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frontier_search as search


def key(text):
    return sha256(text.encode()).hexdigest()


class FrontierTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(source="source", context="", id="r", input_key="x")
        self.options = {"source": ["a", "alias-a", "rejected", "bad"],
                        "a": ["rejected", "rejected-alias", "bad", "b"],
                        "alias-a": ["rejected-alias", "bad", "b"], "b": []}
        self.classes = {"rejected-alias": "rejected", "alias-a": "a"}
        self.ref = dict(source=key("source"), source_ast=key("source"), teachers=[])
        allow = self.options["source"]
        self.root = dict(uniform32=allow, keys={s: self.normalize("", s)["normalized_sha256"] for s in allow},
                         unresolved_menu=[])
        self.calls = []

    def normalize(self, _, text):
        return dict(ast_sha256=key(text), normalized_sha256=None if text == "bad" else
                    key(self.classes.get(text, text)))

    def native(self, _, row, text, __):
        self.calls.append((row["source"], text))
        valid = text != "bad"
        equiv = valid and text not in {"rejected", "rejected-alias"}
        return dict(accepted=equiv, typed=valid, syntax_reward=.1 * valid, correctness_reward=float(equiv),
                    reward=.1 * valid + equiv, status="BOUNDED_EQUIVALENT" if equiv else "INVALID_PREDICATE",
                    source_ast_sha256=key("source"), candidate_ast_sha256=key(text), positive_sat=True,
                    negative_sat=True, counterexample=not equiv, rewarder_score=float(equiv),
                    solver="sat4j", scope=3, bitwidth=3, maxseq=3, canonical_equal=False,
                    source_canonical=key("source"), candidate_canonical=key(text), command_rules=[])

    def frontier(self, expand=True):
        self.addCleanup(patch.stopall)
        patch.object(search, "checked_native", self.native).start()
        patch.object(search, "mutation_menu", lambda _, text: self.options[text]).start()
        patch.object(search, "normalize_menu", lambda options, c, n, _: (
            {s: n(c, s)["normalized_sha256"] for s in options}, [])).start()
        larger = SimpleNamespace(check=lambda _: dict(checks=[
            dict(scope=s, bitwidth=4, status="BOUNDED_EQUIVALENT", positive_sat=True, negative_sat=True,
                 counterexample=False, solver="sat4j") for s in (4, 5)]))
        return search.Frontier(self.row, self.root, self.ref, None, SimpleNamespace(normalize=self.normalize),
                               larger, expand)

    def test_only_unique_keys_survive_across_hops(self):
        frontier = self.frontier()
        draws = [frontier.step(i) for i in range(1, 9)]
        self.assertEqual([d["normalized_candidate"] for d in draws if d["discovery"]], [key("a"), key("b")])
        self.assertEqual(sum(d["stage"] == "exhausted" for d in draws), 4)
        self.assertEqual({r[0] for r in self.calls}, {"source"})
        self.assertEqual(len(self.calls), 4)

    def test_single_hop_does_not_expand(self):
        frontier = self.frontier(False)
        draws = [frontier.step(i) for i in range(1, 7)]
        self.assertEqual(sum(d["discovery"] for d in draws), 1)
        self.assertEqual(sum(d["stage"] == "exhausted" for d in draws), 3)

    def test_neural_rejection_excludes_its_alias_and_open_parent_is_root(self):
        frontier = self.frontier()
        rejected = frontier.step(1, dict(candidate="rejected-alias", gpu_s=.5, conditioning_parent_key=None))
        self.assertFalse(rejected["discovery"])
        first = frontier.step(2, dict(candidate="a", gpu_s=.5, conditioning_parent_key=None))
        self.assertTrue(first["discovery"])
        self.assertEqual(frontier.request(3, 3)[2]["key"], key("a"))
        second = frontier.step(3, dict(candidate="b", gpu_s=.5, conditioning_parent_key=None))
        self.assertEqual(second["parent_slot"], 0)
        rest = [frontier.step(i) for i in range(4, 8)]
        self.assertEqual([d["candidate"] for d in rest], ["bad", None, None, None])


if __name__ == "__main__":
    unittest.main()
