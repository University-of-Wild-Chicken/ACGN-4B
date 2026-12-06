"""Boundary behavior of budget-matched chronological resource curves."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frontier_costs as costs


class BudgetCurveTest(unittest.TestCase):
    def test_cuda_batch_is_charged_before_its_first_completed_result(self):
        protocol = dict(model_slots=[1], batch_size=2)
        summary = dict(inputs=2, gpu_s=3., inclusive_startup_wall_s=7., startup_gpu_s=1.,
                       actual_elapsed_wall_s=6.)
        rows = [dict(stage="model", ordinal=1, gpu_s=1.5, wall_s=3., cumulative_gpu_s=3.,
                     inclusive_cumulative_gpu_s=4., cumulative_wall_s=t, inclusive_cumulative_wall_s=7 + t,
                     generation=dict(batch_size=2, decoder_batch=1, batch_gpu_s=3., gpu_s=1.5))
                for t in (5., 6.)]
        self.assertEqual(costs.audit_batch_costs(rows, protocol, summary)["neural_draws"], 2)
        rows[0]["cumulative_gpu_s"] = 1.5
        with self.assertRaises(ValueError):
            costs.audit_batch_costs(rows, protocol, summary)

    def test_zero_gpu_arms_finish_at_zero_and_positive_horizon_uses_neural_endpoint(self):
        def fixture(name, _):
            timings = {"symbolic": [0, 0], "neural-a": [1, 4], "neural-b": [2, 8]}[name]
            counters = {r: timings if "gpu_s" in r else [1, 8] for r in costs.RESOURCES}
            protocol = dict.fromkeys(("acgn", "schedule_sha256", "menu_sha256", "references_sha256",
                                      "cohort", "budget", "batch_size", "verifier_sha256", "normalizer_sha256", "source_sha256"), 1)
            summary = dict(arm=name, draws_sha256="", protocol_sha256="", hit_at={}, resource_audit={})
            return protocol, summary, counters, [dict(discoveries=v) for v in (1, 2)]

        with patch.object(costs, "read_arm", side_effect=fixture):
            result = costs.compare(["symbolic", "neural-a", "neural-b"])
        gpu = result["resource_curves"]["gpu_s"]
        self.assertEqual(gpu["common_horizon"], 4)
        self.assertEqual(gpu["points"][0]["arms"]["symbolic"]["discoveries"], 2)
        self.assertEqual(gpu["points"][0]["arms"]["neural-a"]["discoveries"], 0)
        self.assertEqual(gpu["points"][-1]["arms"]["neural-a"]["discoveries"], 2)
        self.assertEqual(gpu["points"][-1]["arms"]["neural-b"]["discoveries"], 1)
        self.assertGreater(result["resource_curves"]["sat_calls"]["common_horizon"], 0)
