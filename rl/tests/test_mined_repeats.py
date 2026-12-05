import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from rl.equality_explorer.train_mined import BlindRewarder


def digest(text):
    return sha256(text.encode()).hexdigest()


class MinedRepeatTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.run = Path(scratch.name)
        self.inputs = [SimpleNamespace(input_key=digest(name), row={"context": ""}) for name in ("A", "B")]
        blind = self.run / "blind"
        blind.mkdir()
        with (blind / "selected-reward-exclusions.jsonl").open("w") as stream:
            for source in self.inputs:
                print(json.dumps(dict(input_key=source.input_key, source_ast_sha256=digest("source"),
                                      normalized_source_sha256=digest("source"), normalized_teacher_sha256=[digest("teacher")])),
                      file=stream)
        self.normalizer = Mock()

    def rewarder(self, penalty, untyped=1.0, **options):
        return BlindRewarder(self.run, {r.input_key for r in self.inputs}, self.normalizer, penalty, untyped,
                             **options)

    def accepted(self, rewarder, text, normalized, recognized=False, source=0):
        raw = digest(text)
        self.normalizer.normalize.return_value = dict(ast_sha256=raw, normalized_sha256=digest(normalized))
        verdict = dict(accepted=True, typed=True, status="BOUNDED_EQUIVALENT", syntax_reward=0.1,
                       correctness_reward=1., reward=1.1, positive_sat=True, negative_sat=True,
                       counterexample=False, rewarder_score=1., solver="sat4j", scope=3, bitwidth=3, maxseq=3,
                       source_ast_sha256=digest("source"), candidate_ast_sha256=raw, canonical_equal=recognized,
                       source_canonical=digest("left"), candidate_canonical=digest("left" if recognized else "right"),
                       command_rules=[])
        return rewarder.score(self.inputs[source], text, verdict, 2.)

    def test_repeat_history_is_per_input_and_separate_from_novelty_credit(self):
        scorer = self.rewarder(1.)
        first = self.accepted(scorer, "can-dis-covered", "same normal form", recognized=True)
        self.assertEqual((first["prior_occurrences"], first["novelty_reward"], first["reward"]), (0, 0., 1.1))
        alias = self.accepted(scorer, "equivalent alias", "same normal form")
        self.assertEqual((alias["prior_occurrences"], alias["repeat_reward"], alias["novelty_reward"]), (1, -1., 2.))
        self.assertAlmostEqual(alias["reward"], 2.1)
        again = self.accepted(scorer, "equivalent alias", "same normal form")
        self.assertEqual((again["prior_occurrences"], again["novelty_decision"]), (2, "normalized_repeat"))
        self.assertAlmostEqual(again["reward"], 0.1)
        other = self.accepted(scorer, "equivalent alias", "same normal form", source=1)
        self.assertEqual((other["prior_occurrences"], other["novelty_reward"]), (0, 2.))

    def test_teacher_repeats_keep_base_components_and_zero_control_changes_no_reward(self):
        for penalty in (0., 1.):
            scorer = self.rewarder(penalty)
            first = self.accepted(scorer, "teacher", "teacher")
            again = self.accepted(scorer, "padded teacher", "teacher")
            self.assertEqual(first["reward"], 1.1)
            self.assertEqual((again["syntax_reward"], again["correctness_reward"], again["novelty_reward"]), (.1, 1., 0.))
            self.assertEqual(again["novelty_decision"], "normalized_teacher")
            self.assertAlmostEqual(again["reward"], 1.1 - penalty)
            self.assertNotIn("repeat_scale", again)
            self.assertEqual(scorer.finish_group(), {})

    def test_malformed_and_unresolved_have_constant_cost_and_original_syntax_reward(self):
        for repeat, untyped in ((1., 1.), (0., 1.), (0., 0.), (3., .5)):
            scorer = self.rewarder(repeat, untyped)
            for syntax, texts in ((0., ['( "a  b"', '( "a b"', '( "a  b"']),
                                  (.1, ['one missing', 'one unknown', 'one missing'])):
                verdict = dict(accepted=False, typed=False, syntax_reward=syntax, correctness_reward=0., reward=syntax)
                results = [scorer.score(self.inputs[0], text, verdict, 2.) for text in texts]
                self.assertEqual([s["prior_occurrences"] for s in results], [0, 0, 1])
                for result in results:
                    self.assertEqual(result["repeat_key_kind"], "rendered_text")
                    self.assertEqual((result["repeat_reward"], result["untyped_reward"]), (0., -untyped))
                    self.assertEqual(result["novelty_reward"], 0.)
                    self.assertAlmostEqual(result["reward"], syntax - untyped)
        self.normalizer.normalize.assert_not_called()

    def test_typed_counterexample_and_alias_pay_only_for_the_repeat(self):
        for adaptive, third_cost in ((False, 1.), (True, 1.5)):
            with self.subTest(adaptive=adaptive):
                scorer = self.rewarder(1., 4., adaptive_repeats=adaptive)
                texts = ("wrong", "padded wrong", "wrong")
                for n, (text, cost) in enumerate(zip(texts, (0., 1., third_cost))):
                    raw = digest(text)
                    self.normalizer.normalize.return_value = dict(ast_sha256=raw, normalized_sha256=digest("wrong"))
                    verdict = dict(accepted=False, typed=True, syntax_reward=.1, correctness_reward=0., reward=.1,
                                   source_ast_sha256=digest("source"), candidate_ast_sha256=raw)
                    result = scorer.score(self.inputs[0], text, verdict, 2.)
                    self.assertEqual(result["repeat_key_kind"], "normalized_ast")
                    self.assertEqual(result["prior_occurrences"], n)
                    self.assertEqual((result["repeat_reward"], result["untyped_reward"]), (-cost, 0.))
                    self.assertAlmostEqual(result["reward"], .1 - cost)

    def test_reject_invalid_penalty(self):
        for value in (-.1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                self.rewarder(value)
            with self.assertRaises(ValueError):
                self.rewarder(0., value)
        for value in (None, 1e308):
            with self.assertRaises(ValueError):
                self.rewarder(value, adaptive_repeats=True)

    def test_adaptive_costs_follow_normalized_counts_without_changing_novelty(self):
        scorer = self.rewarder(1., adaptive_repeats=True)
        covered = self.accepted(scorer, "CanDis form", "rewrite", recognized=True)
        novel = self.accepted(scorer, "off-CanDis alias", "rewrite")
        repeated = self.accepted(scorer, "another alias", "rewrite")
        teacher = self.accepted(scorer, "padded teacher", "teacher")
        teacher_again = self.accepted(scorer, "teacher", "teacher")
        identity = self.accepted(scorer, "padded source", "source")

        self.assertEqual([r["repeat_reward"] for r in (covered, novel, repeated)], [0., -1., -1.5])
        self.assertEqual([r["novelty_reward"] for r in (covered, novel, repeated)], [0., 2., 0.])
        self.assertEqual((teacher["novelty_reward"], teacher_again["repeat_reward"]), (0., -1.))
        self.assertEqual(identity["novelty_decision"], "normalized_input")
        self.assertEqual((repeated["syntax_reward"], repeated["correctness_reward"]), (.1, 1.))

        scorer.finish_group()
        other = self.accepted(scorer, "off-CanDis alias", "rewrite", source=1)
        self.assertEqual((other["prior_occurrences"], other["repeat_reward"], other["novelty_reward"]),
                         (0, 0., 2.))

    def test_controller_uses_only_typed_draws_and_updates_between_groups(self):
        scorer = self.rewarder(1., untyped=.75, adaptive_repeats=True)
        for _ in range(4):
            self.accepted(scorer, "teacher", "teacher")

        def invalid_draws():
            for syntax, text in ((0., "("), (.1, "one missing")):
                verdict = dict(accepted=False, typed=False, syntax_reward=syntax, correctness_reward=0.,
                               reward=syntax)
                for _ in range(3):
                    score = scorer.score(self.inputs[0], text, verdict, 2.)
                    self.assertEqual((score["repeat_reward"], score["untyped_reward"]), (0., -.75))
                    self.assertAlmostEqual(score["reward"], syntax - .75)

        invalid_draws()
        self.assertEqual(scorer.repeat_scale, 1.)
        self.assertEqual(scorer.finish_group(), dict(repeat_scale=1., next_repeat_scale=1.0625,
                                                     typed_draws=4, typed_repeats=3))
        invalid_draws()
        self.assertEqual(scorer.finish_group(), dict(repeat_scale=1.0625, next_repeat_scale=1.0625,
                                                     typed_draws=0, typed_repeats=0))
        self.accepted(scorer, "teacher", "teacher", source=1)
        repeated = self.accepted(scorer, "padded teacher", "teacher", source=1)
        self.assertEqual(repeated["repeat_scale"], 1.0625)
        self.assertEqual(repeated["repeat_reward"], -1.0625)
        scorer.finish_group()
        self.assertEqual(scorer.repeat_scale, 1.0625)

    def test_adaptive_scale_and_charge_are_bounded_and_recover(self):
        scorer = self.rewarder(.5, adaptive_repeats=True)
        for _ in range(16):
            for _ in range(8):
                self.accepted(scorer, "teacher", "teacher")
            scorer.finish_group()
        self.assertEqual(scorer.repeat_scale, 2.)
        capped = self.accepted(scorer, "teacher", "teacher")
        self.assertEqual(capped["repeat_reward"], -1.)
        scorer.finish_group()

        for group in range(13):
            for sample in range(8):
                fresh = f"fresh {group} {sample}"
                self.assertEqual(self.accepted(scorer, fresh, fresh)["repeat_reward"], 0.)
            scorer.finish_group()
        self.assertEqual(scorer.repeat_scale, .5)
        for _ in range(8):
            self.accepted(scorer, "teacher", "teacher")
        scorer.finish_group()
        self.assertEqual(scorer.repeat_scale, .625)
