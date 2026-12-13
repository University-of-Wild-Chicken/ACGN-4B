"""The search fallback only rejects one typed, unskolemizable expression."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_child_recovery as child


class RecoveryTest(unittest.TestCase):
    def test_bound_to_both_asts_error_and_negative_verdict(self):
        # Use a fixture rather than requiring the archived searches for retraining.
        row = dict(id=child.EXPECTED[0])
        v = dict(
            id=191,
            typed=True,
            accepted=False,
            correctness_reward=0,
            source_ast_sha256=child.EXPECTED[1],
            candidate_ast_sha256=child.EXPECTED[2],
        )
        native = dict(
            **v,
            status="CANONICAL_ERROR",
            detail="IllegalStateException: A bound variable occurrence has incompatible declaration type evidence"
        )
        v.update(
            pinned_candis_error=native,
            canonical_status=native["status"],
            canonical_equal=None,
            status="SOLVER_ERROR",
            detail=child.recovery.SKOLEMIZATION_ERROR,
            syntax_reward=0.1,
            reward=0.1,
            rewarder_score=None,
            scope=3,
            bitwidth=3,
            maxseq=3,
        )
        with child.scope():
            matches = child.recovery.matches
            self.assertTrue(matches(row, v))
            self.assertFalse(matches(dict(id="other"), v))
            for change in (
                dict(accepted=True),
                dict(correctness_reward=1),
                dict(detail="other"),
                dict(candidate_ast_sha256="x"),
                dict(source_ast_sha256="y"),
                dict(solver="sat4j"),
                dict(scope=5),
                dict(counterexample=False),
            ):
                self.assertFalse(matches(row, dict(v, **change)))
        self.assertFalse(child.recovery.matches(row, v))

    def test_archived_replay_if_available(self):
        if not (child.OUT / "replay.json").exists():
            self.skipTest("No interrupted 7498 in this replication")
        child.verify(child.CHILD / "seed-7498" / child.ARM)
