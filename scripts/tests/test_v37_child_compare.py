"""Exact-boundary and scoring checks using small CPU fixtures."""

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from v37_child_train import check_jobs, parent_initializer, SOURCE, TENSOR
import v37_child_compare as c


class ChildTests(unittest.TestCase):
    def test_prompt_seed_and_step_drift(self):
        import v37_hard_train as t

        row = dict(input_key="k")
        jobs = [("rl", i, [(row, None, dict(prompt_sha256="p"))]) for i in range(1, 707)]
        events = [
            dict(stage="rl", step=i, prompt_sha256="p", seeds=t.seed_group(i, row))
            for i in range(1, 707)
        ]
        check_jobs(jobs, events)
        for drift in [
            dict(seeds=events[0]["seeds"]),
            dict(prompt_sha256="other"),
            dict(step=1),
            dict(stage="rest"),
        ]:
            with self.assertRaises(ValueError):
                check_jobs(jobs, events[:-1] + [dict(events[-1], **drift)])
        with self.assertRaises(ValueError):
            check_jobs(jobs[:-1], events[:-1])

    def test_sft_loaded_and_verified_before_any_update(self):
        import torch

        obj = object()

        def load(args, receipt):
            self.assertEqual(args.adapter, SOURCE / "adapter")
            return obj, None, dict(trainable_parameters=21233664)

        tensors = {f"{i}.lora_{kind}.weight": torch.ones(1) for kind in ("A", "B") for i in range(128)}

        def call():
            return parent_initializer(load)(SimpleNamespace(stage="rl", adapter=None), None)

        with patch("peft.get_peft_model_state_dict", return_value=tensors):
            with self.assertRaises(ValueError):
                call()
            with patch("v37_hard_train.parameter_digest", return_value=TENSOR):
                _, _, info = call()
                self.assertEqual(info["initial_adapter"]["sha256"], TENSOR)
                self.assertFalse(info["initial_adapter"]["all_B_zero"])
                for v in tensors.values():
                    v.zero_()
                with self.assertRaises(ValueError):
                    call()

    def test_clustered_unhit_parent_and_fixed_seeds(self):
        labels = [f"{s}/{a}" for s in c.FRESH for a in c.ARMS]
        sets = {l: {c.PRIMARY: set(), c.DIRECT: set()} for l in labels}
        for seed in c.FRESH:
            sets[f"{seed}/sft-only"][c.PRIMARY].update([("h", "k"), ("x", "v")])
            sets[f"{seed}/sft-rlvr"][c.PRIMARY].add(("h", "k"))
        groups = {True: [["h"], ["none"]], False: [["h", "x"], ["none"]]}
        with patch.object(c.scoring, "groups_for", return_value=groups):
            effects = c.paired(sets, {}, {"h", "none"}, {"h"})
        self.assertEqual(
            effects[c.DELTA][c.PRIMARY],
            dict(mean=-1.0, paired95=[-2.0, 0.0], per_seed=[-1] * 3, parents=2),
        )
        self.assertEqual(effects[c.DELTA]["strict_outside_humans"]["mean"], 0.0)

    def test_exclusions_and_first_promotion(self):
        pair = ("a", "n")
        for support in [("actual",), ("possible",), ("original",), ()]:
            flags = c.scoring.classifications(
                pair,
                False,
                True,
                True,
                set(),
                *({pair} if name in support else set() for name in ("actual", "possible", "original")),
            )
            self.assertEqual(flags[c.PRIMARY], not support)
            self.assertEqual(flags["strict_descendant_outside"], not support)
            self.assertFalse(flags[c.DIRECT])
        # The same normalized target for another predicate is eligible.
        flags = c.scoring.classifications(("b", "n"), True, True, True, {pair}, {pair}, {pair}, {pair})
        self.assertTrue(flags[c.DIRECT])

    def test_cost_truncation_includes_exact_cap(self):
        curves = []
        for s in c.FRESH:
            for a, limit in zip(c.ARMS, (4, 3)):
                curves.append(
                    dict(
                        label=f"{s}/{a}",
                        total={x: limit for x in c.AXES},
                        strict_outside={x: [(3, []), (limit, [])] for x in c.AXES},
                    )
                )
        for result in c.caps(curves).values():
            self.assertEqual(result["cap"], 3)
            self.assertEqual(result["means"], dict(zip(c.ARMS, (1, 2))))


if __name__ == "__main__":
    unittest.main()
