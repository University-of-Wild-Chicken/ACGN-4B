import unittest

import torch

from rl.equality_explorer.exclusion_decode import CompletionHistory, ExcludingSampler, forbidden


class ExclusionDecodingTests(unittest.TestCase):
    def test_stops_at_already_completed_body_and_cap(self):
        history = CompletionHistory(3)
        for path in ([], [2], [2, 3, 4]):
            history.add(path)
        stops = {5, 6}
        self.assertEqual(set(forbidden(history.root, stops, False)), stops)
        self.assertEqual(set(forbidden(history.root.children[2], stops, False)), stops)
        extended = history.root.children[2].children[3]
        self.assertEqual(set(forbidden(extended, stops, False)), set())
        self.assertEqual(set(forbidden(extended, stops, True)), {4})
        self.assertFalse(history.contains([2, 3]))
        self.assertTrue(history.contains([2, 3, 4]))

    def test_sampling_uses_only_each_rows_history(self):
        histories = [CompletionHistory(2), CompletionHistory(2)]
        histories[0].add([3])
        histories[0].add([3, 4])
        processor = ExcludingSampler(histories, [81, 82], 1, 2, {5, 6}, .8, "cpu")
        processor.uniforms.fill_(.5)
        ids = torch.tensor([[0], [0]])
        first = torch.full((2, 7), -100.0)
        first[:, 3] = 0
        self.assertEqual(processor(ids, first).argmax(-1).tolist(), [3, 3])
        second = torch.tensor([[0., 0., 0., 0., 9., 9., 9.]]).repeat(2, 1)
        scores = processor(torch.tensor([[0, 3], [0, 3]]), second)
        chosen = scores.argmax(-1).tolist()
        self.assertIn(chosen[0], (0, 1, 2, 3))
        self.assertIn(chosen[1], (4, 5, 6))

    def test_root_ban_preserves_longer_extensions(self):
        history = CompletionHistory(4)
        history.add([1])
        self.assertEqual(set(forbidden(history.root, {9}, False)), set())
        self.assertEqual(set(forbidden(history.root.children[1], {9}, False)), {9})
        self.assertFalse(history.contains([1, 2]))

    def test_only_confirmed_finds_activate_all_observed_aliases(self):
        from rl.equality_explorer.exclusion_decode import VerifiedFinds
        history = VerifiedFinds(6)
        for key in ("source", "teacher", None, "rew"):
            history.apply(dict(normalized_candidate=key, discovery=False, exclude_body=False),
                          [1], [2])
        self.assertFalse(history.blocked.contains([1]))
        self.assertFalse(history.blocked.contains([2]))
        history.apply(dict(normalized_candidate="rew", discovery=True, exclude_body=True),
                      [3], [3])
        for body in ([1], [2], [3]):
            self.assertTrue(history.blocked.contains(body))
        history.apply(dict(normalized_candidate="rew", discovery=False, exclude_body=True),
                      [4], [5])
        self.assertTrue(history.blocked.contains([4]))
        self.assertTrue(history.blocked.contains([5]))
        history.apply(dict(normalized_candidate=None, discovery=False, exclude_body=False),
                      [6], [6])
        self.assertFalse(history.blocked.contains([6]))
        with self.assertRaises(ValueError):
            history.apply(dict(normalized_candidate="rew", discovery=True, exclude_body=True), [], [])

    def test_verifier_ack_waits_for_complete_line_and_binds_exact_proposal(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from rl.equality_explorer.exclusion_decode import VerifierFeedback
        row = dict(id="p", input_key="k", ordinal=2, seed=9, candidate="x")
        ack = dict(row, candidate_sha256=hashlib.sha256(b"x").hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ack.jsonl"
            path.write_text(json.dumps(ack))
            reader = VerifierFeedback(path, 0)
            with self.assertRaises(TimeoutError):
                reader.take(row)
            with path.open("a") as stream:
                stream.write("\n")
            self.assertEqual(reader.take(row), ack)
            with self.assertRaises(ValueError):
                VerifierFeedback(path, 0).take(dict(row, candidate="y"))
