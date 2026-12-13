"""CPU-only regression tests for the recovered, pre-RLVR control."""

from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from replicate import ROOT, digest, read
from rl.equality_explorer import qlora_train
from v37_next_native import seal
import v37_next_search as search
import v37_sft_search as sft


class SFTControlTests(unittest.TestCase):
    def setUp(self):
        # Policy paths are required to be repository-relative, including in fixtures.
        work = TemporaryDirectory(dir=ROOT)
        self.addCleanup(work.cleanup)
        self.study = Path(work.name) / sft.ARM
        self.training = self.study / "training" / sft.ARM
        self.model = self.training / "adapter"
        self.model.mkdir(parents=True)
        self.hard = Path(work.name) / "hard-residual"
        self.original = self.hard / "training/hard-b"
        (self.original / "adapter").mkdir(parents=True)
        copyfile(sft.HARD / "design.json", self.hard / "design.json")
        for name in ("report.json", "adapter/adapter_config.json"):
            copyfile(sft.HARD / "training/hard-b" / name, self.original / name)
        seal(self.hard)
        p = patch.multiple(sft, HARD=self.hard, HARD_SHA256=digest(self.hard / "SHA256SUMS"))
        p.start()
        self.addCleanup(p.stop)
        parent = read(self.original / "report.json")
        self.config = read(self.original / "adapter/adapter_config.json")
        self.config["target_modules"].reverse()
        self.config["base_model_name_or_path"] = "portable/base"
        sft.write(self.model / "adapter_config.json", self.config)
        self.weights = self.model / "adapter_model.safetensors"
        self.weights.write_bytes(b"fixture")
        self.report = dict(
            arm=sft.ARM,
            complete=True,
            stage="sft",
            algorithm="SFT",
            groups=0,
            updates=2732,
            rest_examples=10926,
            rest_adapter_sha256=parent["rest_adapter_sha256"],
            base_revision=parent["base_revision"],
            base_receipt_sha256=parent["base_receipt_sha256"],
            info=parent["info"],
            settings=dict(correctness_policy=None, rest=parent["settings"]["rest"]),
            adapter_sha256=digest(self.weights),
            adapter_config_sha256=digest(self.model / "adapter_config.json"),
        )
        self.set_report()

    def set_report(self, **change):
        sft.write(self.training / "report.json", {**self.report, **change})
        seal(self.training)

    def registered(self):
        with patch("v37_sft_restore.verify") as verify, patch.object(search, "inputs"):
            policy = sft.prepare(self.study)
            verify.assert_called_once_with(self.training)
        return policy

    def test_fixed_seed_schedule_policy_identity_and_shared_registration(self):
        policies = self.registered()
        design = sft.registration(self.study)
        self.assertEqual(search.schedule(design), [(s, "sft-only") for s in (7497, 7498, 7499)])
        self.assertEqual(sft.registry(self.study, design), policies)
        self.assertEqual(policies, search.registry(self.study, search.registration(self.study)))
        self.assertEqual(design["training"]["training_manifest_sha256"], digest(self.training / "SHA256SUMS"))
        design["seeds"][0] = 7496
        sft.write(self.study / "design.json", design)
        with self.assertRaisesRegex(ValueError, "registration"):
            sft.registration(self.study)

    def test_matched_replica_requires_opt_in_at_registration_and_generation(self):
        original = self.report["rest_adapter_sha256"]
        actual = "a" * 64
        self.set_report(replica=True, original_rest_adapter_sha256=original, rest_adapter_sha256=actual)
        replica = SimpleNamespace(verify=Mock())
        with (
            patch.dict(sys.modules, {"v37_sft_replica": replica}),
            patch("v37_sft_restore.verify") as exact,
            patch.object(search, "inputs", return_value=("screen", "bank", {})),
            patch.object(sft, "STUDY", self.study),
            patch.object(search, "series") as series,
            patch.object(sft, "audit"),
            patch("builtins.print") as output,
        ):
            with self.assertRaisesRegex(ValueError, "matched-replica"):
                sft.checkpoint(self.study, self.original)
            policies = sft.prepare(self.study, matched_replica=True)
            replica.verify.assert_called_once_with(self.training)
            design = sft.registration(self.study, matched_replica=True)
            self.assertEqual(design["checkpoint_mode"], "matched-replica")
            self.assertEqual(design["training"]["rest_adapter_sha256"], actual)
            self.assertEqual(design["training"]["original_rest_adapter_sha256"], original)
            self.assertIn("cannot isolate", design["protocol_deviation"])
            self.assertEqual(sft.registry(self.study, design), policies)
            args = ["v37_sft_search.py", "series", "--base", "dummy"]
            with patch.object(sys, "argv", args), self.assertRaisesRegex(ValueError, "matched-replica"):
                sft.main()
            series.assert_not_called()
            with patch.object(sys, "argv", [*args, "--matched-replica"]):
                sft.main()
            self.assertEqual(replica.verify.call_count, 2)
            exact.assert_not_called()
            series.assert_called_once()
            output.assert_any_call(sft.REPLICA_CAVEAT, flush=True)

    def test_replica_cannot_replace_a_failed_exact_restore_or_use_another_parent(self):
        replica = SimpleNamespace(verify=Mock(side_effect=ValueError("replica rejected")))
        with (
            patch.dict(sys.modules, {"v37_sft_replica": replica}),
            patch("v37_sft_restore.verify", side_effect=ValueError("exact rejected")) as exact,
        ):
            with self.assertRaisesRegex(ValueError, "exact rejected"):
                sft.prepare(self.study)
            replica.verify.assert_not_called()
            with self.assertRaisesRegex(ValueError, "replica rejected"):
                sft.prepare(self.study, matched_replica=True)
            exact.assert_called_once_with(self.training)
        self.assertFalse((self.study / "design.json").exists())
        original = self.report["rest_adapter_sha256"]
        for bad in [
            dict(),
            dict(replica=True, rest_adapter_sha256="a" * 64),
            dict(replica=True, original_rest_adapter_sha256="b" * 64, rest_adapter_sha256="a" * 64),
            dict(replica=True, original_rest_adapter_sha256=original, rest_adapter_sha256=original),
            dict(replica=True, original_rest_adapter_sha256=original, rest_adapter_sha256="invalid"),
        ]:
            self.set_report(**bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sft.checkpoint(self.study, self.original, matched_replica=True)
        self.set_report()
        self.registered()
        with self.assertRaisesRegex(ValueError, "matched-replica"):
            sft.registration(self.study, matched_replica=True)

    def test_refuse_unverified_checkpoint_before_design_publication(self):
        with patch("v37_sft_restore.verify", side_effect=ValueError("tensor mismatch")):
            with self.assertRaisesRegex(ValueError, "tensor mismatch"):
                sft.prepare(self.study)
        self.assertFalse((self.study / "design.json").exists())
        self.assertFalse((self.study / "policies.json").exists())

    def test_refuse_rl_updates_incorrect_weights_and_config_drift(self):
        for change in [
            dict(groups=1),
            dict(draws=8),
            dict(updates=706),
            dict(stage="rl"),
            dict(algorithm="RLOO"),
            dict(rest_adapter_sha256="wrong"),
            dict(rest_examples=10925),
        ]:
            with self.subTest(change=change):
                self.set_report(**change)
                with self.assertRaises(ValueError):
                    sft.checkpoint(self.study, self.original)
        path = self.model / "adapter_config.json"
        sft.write(path, {**self.config, "lora_alpha": 33})
        self.set_report(adapter_config_sha256=digest(path))
        with self.assertRaisesRegex(ValueError, "LoRA configuration"):
            sft.checkpoint(self.study, self.original)

    def test_sealed_adapter_tampering_breaks_registry(self):
        self.registered()
        design = read(self.study / "design.json")
        self.weights.write_bytes(b"changed")
        self.set_report(adapter_sha256=digest(self.weights))
        with self.assertRaises(ValueError):
            sft.registry(self.study, design)

    def test_shared_engine_reads_sft_stamps_and_replays_only_new_arms(self):
        entries, stamp = self.registered()
        ref = read(search.REFERENCE)
        previous = ref["model_metadata"]
        args = SimpleNamespace(
            adapter=self.model,
            base=self.study / "base",
            search_seed=7497,
            condition="frontier",
            exclusion="all-sampled",
        )
        model = Mock(generation_config=SimpleNamespace(eos_token_id=previous["eos_ids"]))
        tokenizer = SimpleNamespace(eos_token_id=previous["eos_ids"][0])
        fake = (model, tokenizer, dict(device=previous["gpu"]))
        bank = read(search.BASELINE / "retrieval/training-bank.json")
        event = Mock()
        event.elapsed_time.return_value = 1.0
        with (
            patch.object(qlora_train, "load_model", return_value=fake) as load,
            patch.object(search.frontier_model, "validate_model"),
            patch.object(search.frontier_model, "version", side_effect=previous["packages"].__getitem__),
            patch.object(torch.version, "cuda", previous["cuda_runtime"]),
            patch.object(torch.cuda, "Event", return_value=event),
        ):
            _, metadata = search.policy_for(args, None, bank, entries[sft.ARM], stamp, search.INVOKED)
        settings = load.call_args.args[0]
        self.assertEqual((settings.adapter, settings.stage), (self.model, "evaluate"))
        self.assertEqual(
            (metadata["adapter_algorithm"], metadata["adapter_updates"], metadata["adapter_training_groups"]),
            ("SFT", 2732, 0),
        )
        self.assertIsNone(metadata["correctness_policy"])
        for seed in sft.SEEDS:
            target = self.study / f"seed-{seed}" / sft.ARM
            control = self.hard / f"seed-{seed}/hard-b"
            for folder in (target, control):
                folder.mkdir(parents=True)
                copyfile(search.REFERENCE.parent / "allocation.json", folder / "allocation.json")
            sft.write(
                target / "protocol.json",
                dict(
                    ref,
                    arm=sft.ARM,
                    seed=seed,
                    registered_protocol_sha256=digest(self.study / "design.json"),
                    multiseed_runner_sha256=digest(search.DRIVER),
                    model_metadata=metadata,
                ),
            )
            sft.write(target / "prompt-audit.json", dict(neural_draws=5192))
            seal(target)
        with (
            patch("builtins.print"),
            patch.object(search, "replay_tokenizer", return_value=(tokenizer, {1})),
            patch.object(search, "replay_prompts", return_value=dict(neural_draws=5192)) as check,
        ):
            sft.audit(self.study, args.base, ("screen", "index", bank), entries, stamp)
            self.assertEqual(
                [call.args[1] for call in check.call_args_list],
                [self.study / f"seed-{s}" / sft.ARM for s in sft.SEEDS],
            )
            self.assertTrue(
                all(
                    call.kwargs == dict(index="index", registration=digest(self.study / "design.json"))
                    for call in check.call_args_list
                )
            )
        (target / "allocation.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "allocation"):
            sft.check_protocol(self.study, target, seed, sft.ARM, entries[sft.ARM], stamp)


if __name__ == "__main__":
    unittest.main()
