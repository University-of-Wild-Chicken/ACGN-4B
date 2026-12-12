"""Guard the untuned control, the shared mask and the unmodified historical ledger schema."""
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import v37_next_search as search


class NextSearchTests(unittest.TestCase):
    def test_arm_schedules_and_untuned_identity(self):
        base = dict(adapter=None, training_baseline="untuned")
        arm = search.policy_entry(base)
        self.assertIsNone(arm["adapter_sha256"])
        self.assertEqual(arm["adapter_updates"], 0)
        with self.assertRaises(ValueError):
            search.policy_entry(dict(adapter=None, training_baseline="v3.7"))
        design = dict(
            arms={"base": base, "a": {}}, seeds=list(range(7494, 7500)),
            pair_order=[["a"]] * 3 + [["base", "a"]] * 3,
        )
        self.assertEqual(len(search.schedule(design)), 9)
        for bad in (["base", "base"], ["absent"], ["a"]):
            with self.assertRaises(ValueError):
                search.schedule({**design, "pair_order": design["pair_order"][:-1] + [bad]})

    def test_untuned_rejects_lora_and_mask_drift(self):
        entry = search.policy_entry(dict(adapter=None, training_baseline="untuned"))
        meta = search.read(search.REFERENCE)["model_metadata"].copy()
        meta.update({k: v for k, v in entry.items() if k != "adapter"})
        info = dict(adapter_target_names=[], adapter_targets={}, trainable_parameters=0, quantized_linears=1)
        meta.update(adapter_report_sha256=None, model_info=info, policy_registry_sha256="pinned")
        search.check_model(meta, entry, "pinned")
        for broken in (dict(model_info={**info, "adapter_target_names": ["q_proj"]}),
                       dict(adapter_sha256="adapter"), dict(exclusion="discoveries"),
                       dict(horizon=128), dict(strict_timeout_recovery_sha256=None)):
            with self.assertRaises(ValueError):
                search.check_model({**meta, **broken}, entry, "pinned")

    def test_mask_carries_every_sampled_path_within_input(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[4]))
        tokenizer = SimpleNamespace(eos_token_id=5)
        policy = search.frontier_model.FrontierPolicy(model, tokenizer, None, True, "all-sampled", 7494)
        for slot, tokens in enumerate(([4], [1, 2, 5], [3] * 96), 1):
            draw = dict(input_key="one", normalized_candidate=None, stage="model", ordinal=slot,
                        generation=dict(token_ids=tokens, stopped=len(tokens) < 96))
            policy.observe(draw)
            with self.assertRaisesRegex(ValueError, "Repeated"):
                policy.observe(draw)
        blocked, receipt = policy.exclusion("one", [], with_receipt=True)
        self.assertEqual(receipt["sampled_source_slots"], [1, 2, 3])
        self.assertTrue(all(blocked.contains(body) for body in ([], [1, 2], [3] * 96)))
        self.assertFalse(policy.exclusion("other", []).contains([1, 2]))

    def test_relabel_changes_only_arm_and_checksums(self):
        with TemporaryDirectory() as temp:
            raw, named = Path(temp) / "original", Path(temp) / "untuned"
            raw.mkdir()
            old, new = "ordered-all", "untuned"
            row = dict(arm=old, candidate=old, generation=dict(arm=old), ordinal=9)
            with gzip.open(raw / "draws.jsonl.gz", "wt") as ledger:
                print(json.dumps(row), file=ledger)
            search.write_json(raw / "allocation.json", [])
            protocol = dict(arm=old, allocation_sha256=search.digest(raw / "allocation.json"))
            search.write_json(raw / "protocol.json", protocol)
            search.write_json(raw / "summary.json", dict(
                complete=True, complete_dataset=True, slots=1, arm=old,
                draws_sha256=search.digest(raw / "draws.jsonl.gz"),
                protocol_sha256=search.digest(raw / "protocol.json"),
            ))
            search.name_arm(raw, named, new)
            for name, folder in ((old, raw), (new, named)):
                with gzip.open(folder / "draws.jsonl.gz") as ledger:
                    self.assertEqual(json.load(ledger), {**row, "arm": name})
                self.assertEqual(search.read(folder / "protocol.json"), {**protocol, "arm": name})
                summary = search.read(folder / "summary.json")
                self.assertEqual(summary["draws_sha256"], search.digest(folder / "draws.jsonl.gz"))
                self.assertEqual(summary["protocol_sha256"], search.digest(folder / "protocol.json"))
            with self.assertRaises(ValueError):
                search.name_arm(raw, named, new)


if __name__ == "__main__":
    unittest.main()
