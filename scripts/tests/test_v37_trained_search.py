"""Protect the human-evaluation boundary between transfer and freshly trained policies."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from full_menu_series import seal
from replicate import ROOT, read


class TrainedPolicySeal(unittest.TestCase):
    def test_transfer_weights_cannot_be_sealed_as_the_trained_control(self):
        historical = ROOT / "evidence/v3.7/full-menu-multiseed/seed-7494/rloo-all"
        original = read(historical / "protocol.json")["model_metadata"][
            "adapter_sha256"
        ]
        expected_counts = {12: 125, 13: 284}
        with TemporaryDirectory() as scratch:
            dest = Path(scratch) / "rloo-all"
            with self.assertRaises(ValueError):
                seal(
                    historical,
                    dest,
                    "rloo",
                    "all-sampled",
                    expected_counts=expected_counts,
                    adapter_sha256="a" * 64,
                    correctness_policy="verified",
                )
            with self.assertRaises(ValueError):
                seal(
                    historical,
                    dest,
                    "rloo",
                    "all-sampled",
                    expected_counts=expected_counts,
                    adapter_sha256=original,
                    correctness_policy="all-verified",
                )
            self.assertFalse(dest.exists())
            seal(
                historical, dest, "rloo", "all-sampled", expected_counts=expected_counts
            )
            self.assertEqual(
                (dest / "SHA256SUMS").read_bytes(),
                (historical / "SHA256SUMS").read_bytes(),
            )

    def test_policies_may_converge_to_identical_final_tensors(self):
        from unittest.mock import patch
        from v37_trained_search import COMMIT, DESIGN, registry
        from rl.equality_explorer.exclusion_mutation import write_json

        arms = {"rloo-all": "all-verified", "escape-all": "candis-escape"}
        entries = {
            arm: {
                "adapter_sha256": "e" * 64,
                "initial_lora_sha256": "a" * 64,
                "correctness_policy": policy,
            }
            for arm, policy in arms.items()
        }
        with TemporaryDirectory() as scratch:
            study = Path(scratch)
            (study / "training").mkdir()
            write_json(
                study / "training/registration.json",
                {"design_sha256": DESIGN, "acgn_commit": COMMIT},
            )
            with patch(
                "v37_trained_search.policy_entry",
                side_effect=lambda _, arm, *rest: entries[arm],
            ):
                registered, _ = registry(study, {"arms": arms}, publish=True)
            self.assertEqual(entries, registered)
