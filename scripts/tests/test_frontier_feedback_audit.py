"""Replay the ordinary 32-slot frontier exclusions under both generations of receipts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_feedback_audit import recorded_arm, replay_rows
from frontier_model import HORIZON, FrontierPolicy
from rl.equality_explorer.hybrid_neural import prompt_digest


class FeedbackReplayTest(unittest.TestCase):
    def setUp(self):
        self.stops = {2, 7}
        self.tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda ids, **_: " ".join(map(str, ids)))

    def make_rows(self, mode):
        rows, bodies = [], []
        for index, slot in enumerate((1, 2, 9, 10, 17, 18, 25, 26)):
            body = (10 + index,) if mode == "all-sampled" else (10,)
            generation = dict(token_ids=[*body, 2 if index % 2 else 7], stopped=True, prompt_tokens=1,
                              prompt_sha256=prompt_digest([81]), bm25_example_ids=[], known_pivots=0,
                              conditioning_parent_key=None, mask_sources=[], masked_keys=0,
                              blocked_token_sequences=len(bodies), blocked_tokens_sha256=prompt_digest(bodies))
            if mode == "all-sampled":
                generation.update(sampled_source_slots=[d["ordinal"] for d in rows], extra_sampled_paths=index)
                bodies.append(body)
            rows.append(dict(stage="model", ordinal=slot, input_key="q", generation=generation,
                             discovery=False, candidate=str(body[0]), normalized_candidate=None))
        return rows

    def check(self, records, metadata):
        protocol = dict(cohort=1, model_metadata=dict(condition="frontier", horizon=HORIZON, **metadata))
        with patch.object(FrontierPolicy, "prompt", return_value=([81], [], 1, None)):
            return replay_rows(protocol, records, {"q": {}}, None, self.tokenizer, self.stops)

    def test_legacy_discoveries_and_all_sampled(self):
        self.assertEqual(self.check(self.make_rows("discoveries"), {}), 8)
        metadata = dict(exclusion="all-sampled", eos_ids=[2, 7])
        rows = self.make_rows("all-sampled")
        self.assertEqual(self.check(rows, metadata), 8)
        target = rows[1]
        target["generation"]["sampled_source_slots"] = []
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.check(rows, metadata)
        target["generation"]["sampled_source_slots"] = [1]
        target["candidate"] = "10"
        target["generation"]["token_ids"] = [10, 2]  # Same body with a different terminator.
        with self.assertRaisesRegex(ValueError, "blocked token sequence"):
            self.check(rows, metadata)

    def test_protocol_arm_identity(self):
        base = dict(condition="open")
        self.assertEqual(recorded_arm(base), "bm25-open")
        self.assertEqual(recorded_arm(dict(base, exclusion="all-sampled")), "bm25-open-all-sampled")
        rloo = dict(condition="frontier", adapter_algorithm="RLOO")
        self.assertEqual(recorded_arm(rloo), "bm25-frontier-rloo")
        self.assertEqual(recorded_arm(dict(rloo, exclusion="all-sampled")), "bm25-frontier-rloo-all-sampled")


if __name__ == "__main__":
    unittest.main()
