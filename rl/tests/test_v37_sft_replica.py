import copy
import unittest

from v37_sft_replica import verify_steps


class TestReplica(unittest.TestCase):
    def setUp(self):
        self.orig = [
            dict(
                step=i,
                stage="rest",
                gradient_norm=4.0,
                tokens=6,
                sampling_cuda_s=0.0,
                sat_calls=0,
                replay_cuda_s=1.0,
                wall_s=i + 1,
                cuda_s=i,
                loss=0.1,
                kl_sum=0.04,
                examples=[dict(target_ids=[1, 2], prompt_sha256="a")],
            )
            for i in (1, 2)
        ]
        self.replica = copy.deepcopy(self.orig)
        self.replica[0]["gradient_norm"] += 0.00011
        self.replica[1]["loss"] -= 0.0001

    def test_measured_drift(self):
        curve, diff = verify_steps(self.replica, self.orig)
        self.assertEqual(len(curve), 2)
        self.assertEqual(diff["numeric_differences"], 2)
        self.assertAlmostEqual(diff["step_one_gradient_delta"], 0.00011)

    def test_no_rl(self):
        self.replica[1]["stage"] = "rl"
        with self.assertRaises(ValueError):
            verify_steps(self.replica, self.orig)

    def test_no_reordered_target(self):
        self.replica[1]["examples"][0]["target_ids"].reverse()
        with self.assertRaises(ValueError):
            verify_steps(self.replica, self.orig)

    def test_no_forward_mismatch_at_start(self):
        self.replica[0]["loss"] = 1
        with self.assertRaises(ValueError):
            verify_steps(self.replica, self.orig)

    def test_no_missing_step(self):
        with self.assertRaises(ValueError):
            verify_steps(self.replica[:1], self.orig)
