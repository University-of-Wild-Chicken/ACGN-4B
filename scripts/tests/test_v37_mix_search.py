"""Test the alternating search without opening a CUDA context."""

from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_mix_search as m


class MixSearchTests(unittest.TestCase):
    def test_budget_and_order(self):
        allocation = m.allocation()
        schedules = [m.starters(seed, allocation) for seed in m.SEEDS]
        self.assertTrue(all(schedules[0][k] != schedules[1][k] for k in schedules[0]))
        self.assertNotEqual(schedules[0], schedules[2])
        for first in schedules:
            total, human = Counter(), Counter()
            for start in range(0, 409, 8):
                self.assertEqual(len({first[r["input_key"]] for r in allocation[start : start + 8]}), 1)
            for r in allocation:
                seq = [m.member(first[r["input_key"]], i + 1) for i in range(r["draws"])]
                self.assertTrue(all(a != b for a, b in zip(seq, seq[1:])))
                self.assertEqual([seq[:12].count(a) for a in m.MEMBERS], [6, 6])
                total.update(seq)
                if r["origin"] == "alloy4fun":
                    human.update(seq)
            self.assertEqual(total, dict.fromkeys(m.MEMBERS, 2596))
            self.assertEqual(sorted(human.values()), [1378, 1379])

    def test_bad_route_or_training_mode(self):
        with self.assertRaises(ValueError):
            m.member(m.SFT, 0)
        model = SimpleNamespace(
            active_adapters=["default"],
            training=False,
            parameters=lambda: [],
            set_adapter=lambda *args, **kwargs: None,
        )
        with self.assertRaises(ValueError):
            m.select(model, m.RL)
        model.training = True
        with self.assertRaises(ValueError):
            m.select(model, m.SFT)

    def test_same_history_after_switch(self):
        class Adapter:
            training = False

            def set_adapter(self, name, inference_mode):
                self.active_adapters = [name]
                self.inference = inference_mode

            def parameters(self):
                return []

        class Policy:
            model = Adapter()

            def __init__(self):
                self.history = []

            def observe(self, draw):
                self.history.append(draw)

            def generate_many(self, requests):
                return [
                    dict(
                        batch_gpu_s=1.0,
                        gpu_s=1.0,
                        seen=list(self.history),
                        model=self.model.active_adapters[0],
                    )
                ]

        policy = Policy()
        mixed = m.Alternating(
            policy, dict(x=m.SFT, y=m.RL), {a: dict(adapter_sha256=a) for a in m.MEMBERS}
        )
        with patch("torch.cuda.Event") as event:
            event.return_value.elapsed_time.return_value = 25.0
            req = lambda key, q: (dict(input_key=key), [], {}, q, q)
            for q in (1, 2, 3):
                (g,) = mixed.generate_many([req("x", q)])
                self.assertEqual(g["policy_arm"], m.SFT if q != 2 else m.RL)
                self.assertEqual(m.NAMES[g["policy_arm"]], g["model"])
                self.assertTrue(policy.model.inference)
                self.assertEqual(g["seen"], list(range(1, q)))
                self.assertEqual(g["batch_gpu_s"], 1.025)
                mixed.observe(q)
            with self.assertRaises(ValueError):
                mixed.generate_many([req("x", 1), req("y", 1)])

    def test_one_history_per_input(self):
        allocation = [dict(input_key="x", origin="alloy4fun", draws=2)]
        registry = {"policies": {m.ARM: dict(members={a: dict(adapter_sha256=a) for a in m.MEMBERS})}}
        gen = [
            dict(
                input_key="x",
                stage="model",
                ordinal=i + 33,
                model_ordinal=i + 1,
                generation=dict(
                    policy_arm=a,
                    policy_sha256=a,
                    model_ordinal=i + 1,
                    sampled_source_slots=[],
                    known_pivots=0,
                    decoder_batch=i + 1,
                    switch_batch_gpu_s=0.0,
                    batch_gpu_s=1.0,
                    conditioning_parent_slot=0,
                ),
                discovery=False,
            )
            for i, a in enumerate(m.MEMBERS)
        ]
        with patch.multiple(
            m,
            allocation=lambda: allocation,
            starters=lambda *args: {"x": m.SFT},
            read=lambda p: registry,
            rows=lambda p: gen,
        ):
            with self.assertRaisesRegex(ValueError, "shared history"):
                m.verify_routes(Path("."), 7497)
            gen[1]["generation"]["sampled_source_slots"] = [33]
            gen[1]["generation"]["policy_sha256"] = m.SFT
            with self.assertRaisesRegex(ValueError, "routing"):
                m.verify_routes(Path("."), 7497)


if __name__ == "__main__":
    unittest.main()
