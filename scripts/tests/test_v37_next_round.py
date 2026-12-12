import itertools
import unittest
from collections import Counter
from copy import deepcopy

from v37_embargo import guard_bank, scoped, split
from v37_next_native import pool
from v37_hard_reward import CARDINALITY_TESTS, group_credit, passes_stress, tier
from v37_next_compare import EARLY, HARD, UNTUNED, estimate, plan
from rl.equality_explorer.qlora_oracle import input_key


def item(key="a", **kw):
    result = dict(
        normalized_candidate=key,
        verification=dict(typed=key is not None),
        blocked=False,
        stress_required=False,
        stress=[],
        eligible=key is not None,
        quality=dict(proved=True, nontrivial=True, unconditional=True),
    )
    result.update(kw)
    return result


class Credit(unittest.TestCase):
    def test_permutation(self):
        items = [item(), item(), item("b", eligible=False), item(None)]
        expected = None
        for order in itertools.permutations(range(4)):
            scores = deepcopy([items[i] for i in order])
            receipt = group_credit(scores, 1)
            actual = [x for _, x in sorted(zip(order, scores))]
            if expected is None:
                expected = actual
            self.assertEqual(actual, expected)
            self.assertEqual(3, sum(x["quality_reward"] for x in scores))
            self.assertEqual(1, receipt["typed_repeats"])
            self.assertFalse(actual[2]["can_reinforce"])
            self.assertAlmostEqual(actual[0]["reward"], 1.1)

    def test_ineligible(self):
        scores = [
            item(None),
            item(None),
            item("r", unresolved=["obligation"]),
            item("r", unresolved=["obligation"]),
        ]
        self.assertEqual(group_credit(scores, 1)["typed_repeats"], 0)
        for s in scores:
            self.assertEqual(s["reward"], -1)
            self.assertFalse(s["can_reinforce"])

    def test_award(self):
        self.assertEqual(tier(dict(proved=True, trivial=True)), 0.25)
        self.assertEqual(tier(dict(proved=True, nontrivial=True)), 2)
        self.assertEqual(
            tier(dict(proved=True, nontrivial=True, unconditional=True)), 3
        )
        self.assertEqual(tier(dict(proved=False)), 0)
        self.assertEqual(tier(None), 0)
        bad = [item(blocked=True), item("b", eligible=False), item("c", quality=None)]
        group_credit(bad, 1)
        self.assertFalse(any(x["can_reinforce"] for x in bad))

    def test_stress_alias_veto(self):
        grid = [
            dict(solver="sat4j", scope=s, bitwidth=w, mismatch=False)
            for s, w in CARDINALITY_TESTS
        ]
        self.assertTrue(passes_stress(grid, True))
        for bad in [
            grid[:-1],
            grid[::-1],
            grid[:2] + [dict(grid[-1], mismatch=True)],
            grid[:2] + [dict(grid[-1], status="timeout")],
            [],
        ]:
            self.assertFalse(passes_stress(bad, True))
            sample = [item(stress_required=True, stress=bad), item()]
            group_credit(sample, 1.0)
            self.assertTrue(
                all(s["reward"] < 0 and not s["can_reinforce"] for s in sample)
            )
        self.assertEqual(pool(["outside_selection", "inconclusive"]), "inconclusive")
        self.assertEqual(pool(["inconclusive", "counterexample"]), "counterexample")

    def test_adaptive_bounds(self):
        for n in [2, 8, 16]:
            scores = [item() for _ in range(n)]
            self.assertLessEqual(group_credit(scores, 2.0)["next_repeat_scale"], 2.0)
            self.assertTrue(all(-2 <= x["repeat_reward"] < 0 for x in scores))


class Population(unittest.TestCase):
    def test_embargo(self):
        train = dict(
            split="train",
            family="graphs",
            group="graphs/1",
            id="train",
            context="sig S0 {}",
            source="some S0",
        )
        held = dict(
            train,
            split="test",
            family="lts",
            group="lts/1",
            id="test",
            context="one sig S0 {}",
        )
        test = {input_key(held): held}
        groups = split([train, held], test)
        with self.assertRaises(ValueError):
            split([dict(train, family="trash"), held], test)
        with self.assertRaises(ValueError):
            split([dict(train, context=held["context"]), held], test)
        row = dict(
            train,
            input_key=input_key(train),
            normalized_source="s",
            normalized_candidate="c",
        )
        guard_bank([row], groups, {scoped(held, "s")}, {"lts/1"})
        with self.assertRaises(ValueError):
            guard_bank([row], groups, {scoped(row, "c")}, {"lts/1"})

    def test_pairing(self):
        self.assertEqual(len(plan(UNTUNED)[0]), 9)
        self.assertEqual(len(plan(HARD)[0]), 24)
        arms = ["x", "y"]
        profile = {
            f"{s}/{a}": dict(
                by_input={"k": Counter(human_hits=1, clean=2), "j": Counter(clean=4)}
            )
            for s in EARLY
            for a in arms
        }
        groups = {True: [["k"]], False: [["k", "j"]]}
        out = estimate(profile, groups, arms, EARLY, [("x", "y")])
        self.assertEqual(out["x"]["clean"]["interval95"], [6, 6])
        self.assertEqual(out["x minus y"]["clean"]["interval95"], [0, 0])
        with self.assertRaises(ValueError):
            estimate(profile, groups, arms, EARLY[:1], [])


if __name__ == "__main__":
    unittest.main()
