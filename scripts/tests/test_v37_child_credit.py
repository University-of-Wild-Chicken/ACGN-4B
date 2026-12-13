"""CPU-only fixture tests for the SFT-child verifier and ledger recount."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_child_credit as child


def synthetic_group():
    proof = dict(
        typed=True,
        accepted=True,
        correctness_reward=1,
        rewarder_score=1,
        status="BOUNDED_EQUIVALENT",
        solver="sat4j",
        positive_sat=True,
        negative_sat=True,
        counterexample=False,
        scope=3,
        maxseq=3,
        bitwidth=3,
        source_ast_sha256="s",
        candidate_ast_sha256="c",
        source_canonical="a" * 64,
        candidate_canonical="b" * 64,
        command_rules=[],
        canonical_equal=False,
        pipeline=child.native.PIPELINE,
    )
    hit = dict(
        verification=proof,
        scopes4_5=[dict(proof, scope=n, maxseq=n, bitwidth=4) for n in (4, 5)],
        normalized_candidate="key",
        candidate="some S0",
        eligible=True,
        quality=dict(proved=True, nontrivial=True, unconditional=True, flags=[]),
        blocked=False,
        unresolved=[],
        attempts=[],
        stress_required=False,
        stress=[],
    )
    reject = dict(
        hit,
        candidate="unknown",
        normalized_candidate="bad",
        eligible=False,
        quality=None,
        verification=dict(typed=True, accepted=False),
        scopes4_5=[],
    )
    broken = dict(reject, candidate="-", normalized_candidate=None, verification=dict(typed=False))
    scores = [hit, dict(hit, candidate="some (S0)"), reject] + [deepcopy(broken) for _ in range(5)]
    metrics = child.group_credit(scores, 1.0)
    raw, adv = child.advantages(scores)
    return dict(
        scores=scores,
        controller=metrics,
        rewards=[i["reward"] for i in scores],
        raw_advantages=raw,
        advantages=adv,
    )


class ChildCredit(unittest.TestCase):
    def setUp(self):
        self.row = dict(input_key="entry", id="id", source="not no S0")
        self.refs = dict(source="source", teachers=["known"])

    def test_lineage_requires_actual_sft_and_only_rl(self):
        parent = dict(adapter_sha256="sft", tensor_sha256="tensor")
        design = dict(parent=parent)
        initial = dict(sha256="tensor", all_B_zero=False)
        report = dict(
            arm="sft-rlvr",
            parent=parent,
            info=dict(initial_adapter=initial),
            complete=True,
            steps=706,
            groups=706,
            updates=706,
            draws=5648,
            adapter_sha256="child",
        )
        child.lineage(design, report, parent)
        for change in [
            dict(rest_updates=1),
            dict(rest_examples=1),
            dict(draws=5647),
            dict(info=dict(initial_adapter=dict(initial, all_B_zero=True))),
            dict(info=dict(initial_adapter=dict(initial, sha256="other"))),
            dict(parent=dict(parent, tensor_sha256="other")),
            dict(adapter_sha256="sft"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                child.lineage(design, dict(report, **change), parent)

    def test_same_prompt_seeds_and_masks(self):
        stops = {99}
        paths = [[i, 99] for i in range(8)]
        ref = dict(
            id="id",
            input_key="entry",
            stage="rl",
            step=1,
            prompt_sha256="prompt",
            prompt_tokens=52,
            bm25_example_ids=["id2"],
            seeds=child.train.seed_group(1, self.row),
        )
        event = dict(
            ref,
            token_ids=paths,
            scores=[{}] * 8,
            stopped=[True] * 8,
            masks=child.replay_masks(paths, stops, 96),
        )
        child.check_group(event, ref, self.row, 1, stops)
        for change in [
            dict(step=2),
            dict(examples=[]),
            dict(prompt_sha256="different"),
            dict(bm25_example_ids=[]),
            dict(seeds=ref["seeds"][::-1]),
            dict(stopped=[False] * 8),
            dict(token_ids=paths[:7] + [[0, 99]]),
            dict(masks=[]),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                child.check_group(dict(event, **change), ref, self.row, 1, stops)

    def test_single_alias_award_and_caps(self):
        event = synthetic_group()
        scale = child.replay_credit(event, 1.0)
        self.assertEqual(scale, event["controller"]["next_repeat_scale"])
        self.assertEqual([s["quality_reward"] for s in event["scores"][:2]], [1.5, 1.5])
        self.assertGreater(event["raw_advantages"][2], 0.0)
        self.assertEqual(event["advantages"][2], 0.0)
        counts, surfaces, quality = Counter(), {}, {}
        child.check_awards(event, self.row, self.refs, counts, surfaces, quality, [])
        self.assertEqual(
            (counts["draws"], counts["credited_keys"], counts["nontrivial_keys"]), (8, 1, 1)
        )
        self.assertEqual(counts["positive_rejected_before_cap"], 1)
        self.assertEqual(counts["positive_rejected_after_cap"], 0)
        self.assertEqual(len(surfaces), 2)
        self.assertEqual(len(quality), 2)
        for change in [
            dict(rewards=[0] * 8),
            dict(advantages=event["raw_advantages"]),
            dict(controller=dict(event["controller"], next_repeat_scale=1.0)),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                child.replay_credit(dict(event, **change), 1.0)

    def test_ineligible_credit_fails(self):
        for mod in [
            dict(stress_required=True),
            dict(eligible=False, can_reinforce=False),
            dict(attempts=[dict(status="TIMEOUT")]),
            dict(normalized_candidate="known"),
            dict(scopes4_5=[]),
            dict(unresolved=["conflict"]),
            dict(quality_reward=3),
        ]:
            event = synthetic_group()
            event["scores"][0].update(mod)
            with self.subTest(change=mod), self.assertRaises(ValueError):
                child.check_awards(event, self.row, self.refs, Counter(), {}, {}, [])

    def test_explicit_native_and_immutable_recount(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "audit"
            with patch.object(child, "OUT", out), patch.object(sys, "argv", ["audit"]):
                with self.assertRaises(FileNotFoundError):
                    child.main()
                self.assertFalse(out.exists())
                out.mkdir()
                sys.argv.append("--native")
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    child.main()
                self.assertFalse(list(out.iterdir()))


if __name__ == "__main__":
    unittest.main()
