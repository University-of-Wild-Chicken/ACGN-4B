import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_model import FrontierPolicy, HORIZON
from residual_search import allocate, handoff, schedule_slots
from rl.equality_explorer.exclusion_decode import forbidden
from rl.equality_explorer.exclusion_oracle import OutputHistory


class ResidualTest(unittest.TestCase):
    @staticmethod
    def policy(mode):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 7]))
        tokenizer = SimpleNamespace(eos_token_id=2, encode=lambda s, **_: [99])
        return FrontierPolicy(model, tokenizer, None, True, mode)

    def test_all_token_paths_including_untyped_and_alternative_stop_tokens(self):
        policy = self.policy("all-sampled")

        def observed(slot, key, text, tokens, stopped, normalized):
            policy.observe(
                dict(
                    ordinal=slot,
                    input_key=key,
                    stage="model",
                    candidate=text,
                    normalized_candidate=normalized,
                    generation=dict(token_ids=tokens, stopped=stopped),
                )
            )

        observed(33, "a", "bad", [5, 2], True, None)
        observed(34, "a", "", [7], True, None)
        observed(41, "a", "alias", [9, 10, 7], True, "known")
        observed(42, "a", "capped", [4] * HORIZON, False, None)
        observed(49, "a", "stopped exactly at the cap", [4] * (HORIZON - 1) + [7], True, None)
        mask, receipt = policy.exclusion("a", [], with_receipt=True)
        self.assertEqual(receipt["sampled_source_slots"], [33, 34, 41, 42, 49])
        self.assertEqual((receipt["extra_sampled_paths"], receipt["blocked_token_sequences"]), (5, 5))
        self.assertCountEqual(forbidden(mask.root, (7, 2), False), (7, 2))
        self.assertCountEqual(forbidden(mask.root.children[5], (7, 2), False), (7, 2))
        self.assertTrue(mask.contains([9, 10]))
        self.assertFalse(mask.contains([5, 11]))
        node = mask.root
        for _ in range(HORIZON - 1):
            node = node.children[4]
        self.assertCountEqual(forbidden(node, (7, 2), True), [2, 7, 4])
        self.assertFalse(policy.exclusion("b", []).contains([5]))
        with self.assertRaisesRegex(ValueError, "Repeated"):
            observed(50, "a", "bad", [5, 7], True, None)

    def test_discovery_only_and_can_discovered_spelling(self):
        bad = dict(
            ordinal=33,
            input_key="a",
            stage="model",
            candidate="x",
            normalized_candidate=None,
            generation=dict(token_ids=[51, 2], stopped=True),
        )
        known = dict(
            ordinal=34,
            input_key="a",
            stage="model",
            candidate="y",
            normalized_candidate="k",
            generation=dict(token_ids=[62, 7], stopped=True),
        )
        for mode in ("all-sampled", "discoveries"):
            policy = self.policy(mode)
            policy.observe(bad)
            policy.observe(known)
            mask, receipt = policy.exclusion(
                "a", [dict(key="k", candidate="y", slot=34)], with_receipt=True
            )
            self.assertTrue(mask.contains([62]))
            self.assertTrue(mask.contains([99]))  # Retokenized verified spelling, part of both arms.
            self.assertEqual(mask.contains([51]), mode == "all-sampled")
            self.assertEqual(receipt["blocked_token_sequences"], 3 if mode == "all-sampled" else 2)

    def test_allocation_and_common_prefix(self):
        keys = [str(i) for i in range(441)]
        assigned = allocate(keys, 5192)
        self.assertEqual(assigned, allocate(keys[::-1], 5192))
        self.assertEqual(sorted(assigned.values()), [11] * 100 + [12] * 341)
        left = schedule_slots(11, 11)
        right = schedule_slots(11, 12)
        self.assertEqual(left, right[:44])
        self.assertEqual(len(right), 48)
        self.assertEqual(
            [i + 1 for i, x in enumerate(right) if x], [1, 2, 9, 10, 17, 18, 25, 26, 33, 34, 41, 45]
        )
        self.assertEqual(sum(len(schedule_slots(11, n)) for n in assigned.values()), 20768)

    def test_handoff_restores_negative_and_untyped_and_preserves_untried_roots(self):
        h = OutputHistory()
        root = dict(key="source", candidate="root", slot=0)
        state = SimpleNamespace(
            key="k",
            oracle=SimpleNamespace(histories={"k": h}),
            seen=set(),
            source=root,
            unbuilt=[root],
            pool={},
            frozen_menu=dict(
                uniform32=["q", "q-alias", "oops", "b"],
                keys={"q": "q", "q-alias": "q", "oops": None, "b": "b"},
            ),
        )

        def base(slot, text, dst):
            return dict(
                ordinal=slot,
                input_key="k",
                stage="root",
                candidate=text,
                normalized_candidate=dst,
                typed=dst is not None,
                discovery=False,
                possible_discovery=False,
                exclude_body=False,
                status="INVALID_PREDICATE",
                reason="scope3_rejected" if dst else "untyped",
            )

        prefix = [base(1, "q", "q"), base(2, "oops", None)]
        prefix += [
            dict(ordinal=slot, input_key="k", stage="exhausted", discovery=False) for slot in range(3, 33)
        ]
        handoff(state, prefix, 44, self.policy("all-sampled"))
        self.assertEqual(h.next_ordinal, 33)
        self.assertEqual(h.observed_keys, {"q"})
        self.assertEqual(set(h.evidence), {"q", "oops"})
        self.assertEqual(state.seen, {("typed", "q"), ("untyped", "oops")})
        self.assertEqual(set(state.pool), {("typed", "b")})
        self.assertEqual(state.oracle.budget, 76)
        self.assertEqual(state.unbuilt, [])


if __name__ == "__main__":
    unittest.main()
