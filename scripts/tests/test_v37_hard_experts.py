"""Synthetic fixtures only. No held-out examples or native study inputs."""

from unittest import TestCase
from unittest.mock import patch

from v37_hard_experts import (
    BUDGET,
    MAX_TARGETS,
    SEEDS,
    choose,
    expansions,
    explore,
    length_ok,
    traceback_check,
)


def hit(i, rule="symbolic", family=None):
    return dict(
        status="verified",
        rule=rule,
        candidate="target" + str(i),
        normalized_candidate=str(i),
        quality=dict(family_id=family if family is not None else str(i)),
    )


class ExpertTests(TestCase):
    def test_selection_requires_distinct_keys_and_pairs_collapses(self):
        self.assertEqual(choose([hit(1)]), [])
        with self.assertRaises(ValueError):
            choose([hit(1), hit(1)])
        results = choose([hit(1), hit(2, "qwen"), dict(status="collapsed", candidate="previous")])
        self.assertEqual(
            [(r["candidate"], attempt) for r, attempt in results],
            [("target2", None), ("target1", "previous")],
        )

    def test_cap_and_template_diversity(self):
        values = [hit(1, family="a"), hit(2, family="a")] + [hit(i) for i in range(3, 10)]
        selected = choose(values)
        self.assertEqual(len(selected), MAX_TARGETS)
        self.assertEqual(len({v["quality"]["family_id"] for v, _ in selected}), MAX_TARGETS)

    def test_length_includes_eos_and_no_internal_stop(self):
        class Tokenizer:
            @staticmethod
            def encode(s, add_special_tokens):
                assert not add_special_tokens
                return s

        self.assertTrue(length_ok(Tokenizer(), {8}, [1] * 95))
        self.assertFalse(length_ok(Tokenizer(), {8}, [1] * 96))
        self.assertFalse(length_ok(Tokenizer(), {8}, [1, 8, 2]))
        self.assertFalse(length_ok(Tokenizer(), {8}, []))

    def test_fresh_variables_and_source_only(self):
        context = "sig S0 {} sig S1 in S0 {} one sig V0 in S0 {}"
        options = expansions(context, "(S0 in S1)")
        self.assertTrue(any("V1:" in t for t, _ in options))
        self.assertFalse(any("V0:" in t for t, _ in options))
        self.assertIn("meet-order", {r for _, r in options})
        self.assertIn("comprehension", {r for _, r in expansions(context, "(all V1 : S1 | V1 in S0)")})

    def test_seed_order_neural_priority_and_no_repeated_spelling(self):
        r = dict(input_key="training", context="sig S0 {} sig S1 in S0 {}", source="(S0 in S1)")
        m = dict(uniform32=[])
        q = [dict(candidate="(some S0)", seed=s, ordinal=1) for s in SEEDS]

        def callback(t, rule, parent, seed, slot):
            return dict(
                candidate=t,
                parent=parent,
                seed=seed,
                slot=slot,
                rule=rule,
                status="verified" if rule != "collapse-probe" else "collapsed",
            )

        traces = [explore(r, m, [], bool, callback, q) for _ in range(2)]
        self.assertEqual(traces[0], traces[1])
        ds = traces[0]
        self.assertEqual(ds[0]["rule"], "qwen")
        self.assertEqual(sum(d["rule"] == "qwen" for d in ds), 1)
        self.assertEqual(len(ds), len({d["candidate"] for d in ds}))
        self.assertTrue(any(d["parent"] != r["source"] for d in ds))
        for seed in SEEDS:
            self.assertLessEqual(sum(d["seed"] == seed and d["rule"] != "qwen" for d in ds), BUDGET)

    def test_replay_vetoes_embargo_and_teacher(self):
        r = dict(
            input_key="training",
            source="some S0",
            context="",
            source_norm="s",
            teacher_keys=["t"],
            candidate_keys=[],
            source_ast="left",
        )
        m = dict(uniform32=[], keys={})
        q = [dict(candidate="no S0", seed=1, ordinal=1)]
        v = dict(
            accepted=True,
            status="BOUNDED_EQUIVALENT",
            solver="sat4j",
            scope=3,
            bitwidth=3,
            maxseq=3,
            positive_sat=True,
            negative_sat=True,
            counterexample=False,
            source_ast_sha256="left",
            candidate_ast_sha256="right",
        )
        d = dict(
            candidate="no S0",
            rule="qwen",
            parent=r["source"],
            seed=1,
            slot=1,
            status="verified",
            verification=v,
        )
        for n, blocked in [("t", False), ("n", True)]:
            with patch("v37_hard_experts.collision", return_value=blocked):
                with self.assertRaisesRegex(ValueError, "Invalid demo or rejection"):
                    traceback_check((r, m, [], q), [dict(d, normalized_candidate=n)], set(), bool)
