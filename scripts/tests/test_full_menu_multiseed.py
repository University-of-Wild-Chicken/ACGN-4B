"""Check both registered RNG streams at their real candidate-selection entry points."""
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_model import FrontierPolicy
from frontier_search import Frontier
from full_menu_multiseed import registered_seed, seeded_frontier
from replicate import SEED
from rl.equality_explorer.train import stable_seed


class PairedSeedsTest(unittest.TestCase):
    def test_interleaved_symbolic_streams_preserve_frozen_cpu_seed(self):
        options = sorted(str(i) for i in range(30))
        def make(cls):
            row = dict(input_key="query", id="r", source="q", context="")
            root = dict(uniform32=[], keys={})
            engine = cls(row, root, {"source": "q"}, None, SimpleNamespace(normalize=None), None, True)
            engine.unbuilt.clear()
            engine.pool = {("typed", s): (s, s, engine.source) for s in options}
            engine.oracle = SimpleNamespace(score=lambda g: dict(g, normalized_candidate=g["candidate"], discovery=False))
            return engine
        left, right, cpu = (make(cls) for cls in (seeded_frontier(7494), seeded_frontier(7495), Frontier))
        for engine, root_seed in [(left, 7494), (cpu, SEED), (right, 7495)]:
            expected = stable_seed(root_seed, "frontier-distinct-v1", "query", 41)
            record = engine.step(41)
            self.assertEqual(record["seed"], expected)
            self.assertEqual(record["candidate"], random.Random(expected).choice(options))

    def test_decoder_uses_per_input_seed_and_ordinal(self):
        event = SimpleNamespace(record=lambda: None, synchronize=lambda: None, elapsed_time=lambda _: 1.)
        received = []
        def predict(model, tokenizer, prompts, banned, seeds, *args, **kwargs):
            received.extend(seeds)
            return [([2], True, "") for _ in seeds]
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2]))
        tokenizer = SimpleNamespace(eos_token_id=2)
        inputs = [({"input_key": k}, [], {}, 5, 50) for k in ("a", "b")]
        with patch("torch.cuda.Event", return_value=event), patch(
                "rl.equality_explorer.exclusion_decode.draw_batch", side_effect=predict):
            for root_seed in (7494, 7495, 7496):
                policy = FrontierPolicy(model, tokenizer, None, True, "all-sampled", root_seed)
                with patch.object(policy, "prompt", return_value=([1], [], 1, None)):
                    rows = policy.generate_many(inputs)
                expected = [stable_seed(root_seed, "frontier-bm25-v1", key, 5) for key in ("a", "b")]
                self.assertEqual(received[-2:], expected)
                self.assertEqual([r["seed"] for r in rows], expected)
        self.assertEqual(len(set(received)), 6)

    def test_historical_seed_is_not_a_fresh_replicate(self):
        self.assertEqual(len(registered_seed(7494)), 64)
        with self.assertRaises(ValueError):
            registered_seed(7493)


if __name__ == "__main__":
    unittest.main()
