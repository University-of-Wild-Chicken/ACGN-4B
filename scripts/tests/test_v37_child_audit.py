"""Lightweight checks of the exactly matched SFT-to-RLVR contrast."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_pivot32 import rows, write
from v37_audit_native import publish_rows
import v37_child_audit as audit


class ChildAuditTests(unittest.TestCase):
    def test_only_the_evaluated_parent_and_its_child(self):
        expected = {
            f"{seed}/{arm}": (audit.HARD.parent / arm, seed, arm)
            for seed in (7497, 7498, 7499)
            for arm in ("sft-only", "sft-rlvr")
        }
        self.assertEqual(audit.runs(), expected)
        self.assertEqual(audit.CONTRAST, ("sft-rlvr", "sft-only"))

    def test_lineage_excludes_original_hard_b_and_partial_rl(self):
        pins = dict(
            study_sha256=audit.PARENT_SEAL,
            tensor_sha256="replayed",
            adapter_sha256="sft",
            adapter_config_sha256="config",
            training_report_sha256="report",
            training_sha256="training",
        )
        design = dict(parent=deepcopy(pins))
        shared = dict(base_revision="base", base_receipt_sha256="receipt", complete=True)
        parent = dict(
            **shared,
            arm="sft-only",
            algorithm="SFT",
            adapter_sha256="sft",
            adapter_config_sha256="config",
            rest_adapter_sha256="replayed",
            original_rest_adapter_sha256="unavailable",
            replica=True,
            groups=0,
            updates=2732,
            rest_examples=10926,
        )
        child = dict(
            **shared,
            arm="sft-rlvr",
            adapter_sha256="child",
            groups=706,
            updates=706,
            steps=706,
            draws=5648,
            info=dict(initial_adapter=dict(sha256="replayed", all_B_zero=False)),
            parent=deepcopy(pins),
        )
        audit.check_lineage(design, parent, child, pins)
        for patch_ in [
            dict(info=dict(initial_adapter=dict(sha256="unavailable"))),
            dict(draws=5647),
            dict(updates=705),
            dict(groups=707),
            dict(steps=707),
            dict(rest_examples=1),
            dict(parent={**pins, "training_sha256": "wrong"}),
            dict(base_revision="other"),
            dict(adapter_sha256="sft"),
        ]:
            with self.subTest(change=patch_), self.assertRaises(ValueError):
                audit.check_lineage(design, parent, {**child, **patch_}, pins)
        with self.assertRaises(ValueError):
            audit.check_lineage(dict(parent={**pins, "tensor_sha256": "stale"}), parent, child, pins)

    def test_pooling_binds_every_prior_seal_and_scopes_normalized_key_to_input(self):
        prior = dict(sources={s.name: "seal-" + s.name for s in audit.VETO_STUDIES})
        with patch.object(audit, "validate") as check, patch.object(audit, "excluded") as excluded:
            excluded.return_value = {("one", "x"), ("three", "x")}
            veto = audit.previous_vetoes(prior)
            self.assertEqual(check.call_count, len(audit.VETO_STUDIES))
            for source in audit.VETO_STUDIES:
                check.assert_any_call(source, prior["sources"][source.name])
            self.assertEqual(
                set(excluded.call_args.args[0]),
                {
                    d / ("pairs.jsonl.gz" if d in (audit.GEN, audit.ORIGINAL) else "audit/pairs.jsonl.gz")
                    for d in (*audit.VETO_STUDIES, audit.PARENT)
                },
            )
        status = {
            ("one", "x"): "outside_selection",
            ("two", "x"): "passed_all_stress_bounds",
            ("one", "y"): "outside_selection",
            ("three", "x"): "inconclusive",
        }
        changes = audit.apply_vetoes(status, veto)
        self.assertEqual(
            changes, [dict(input_key="one", normalized_candidate="x", previous="outside_selection")]
        )
        self.assertEqual(status["one", "x"], "counterexample")
        self.assertEqual(status["three", "x"], "inconclusive")
        self.assertTrue(all(status[p] in audit.PASS for p in (("one", "y"), ("two", "x"))))
        with self.assertRaises(ValueError):
            audit.previous_vetoes(dict(sources={}))

    def test_parent_exclusions_checked_per_key_and_ledger_costs_fixed(self):
        fields = dict(typed=3100, typed_repeats=1100, wall_s=1.0, cuda_stream_s=0.8, sat_calls=294)
        runs = {f"{s}/sft-only": dict(**fields, pairs=1) for s in audit.FRESH}
        prior = dict(runs=runs)
        arms = {label: dict(candidate="proposal", stage="model") for label in runs}
        original = [
            dict(input_key="a", normalized_candidate=n, pooled_stress=result, arms=arms)
            for n, result in (("1", "passed_all_stress_bounds"), ("2", "counterexample"))
        ]
        claims = {("a", n): deepcopy(arms) for n in ("1", "2")}
        status = {("a", "1"): "outside_selection", ("a", "2"): "counterexample"}
        audit.check_parent(prior, original, claims, status, runs)
        # A child counterexample can veto a parent pair, even on all three seeds.
        zero = {label: dict(**fields, pairs=0) for label in runs}
        audit.check_parent(prior, original, claims, {k: "counterexample" for k in status}, zero)
        # Equal totals cannot hide a substitution of a formerly rejected pair.
        with self.assertRaisesRegex(ValueError, "excluded"):
            audit.check_parent(
                prior, original, claims, {("a", "1"): "counterexample", ("a", "2"): "outside_selection"}, runs
            )
        drift = deepcopy(runs)
        drift["7499/sft-only"]["sat_calls"] += 1
        with self.assertRaisesRegex(ValueError, "cost"):
            audit.check_parent(prior, original, claims, status, drift)
        claims["a", "1"]["7497/sft-only"]["candidate"] = "changed"
        with self.assertRaisesRegex(ValueError, "claims"):
            audit.check_parent(prior, original, claims, status, runs)

    def test_tuple_curves_survive_recount_and_tampering_does_not(self):
        points = [
            dict(label="7497/sft-rlvr", surviving=dict(wall_s=[(1.25, (3, 2, 1))], slots=[(7, (3, 2, 1))]))
        ]
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            audit.record(folder, "resource-curves", points, True)
            audit.record(folder, "resource-curves", points, False)
            path = folder / "resource-curves.jsonl.gz"
            serialized = list(rows(path))
            serialized[0]["surviving"]["slots"][0][1][0] += 1
            publish_rows(path, serialized)
            with self.assertRaisesRegex(ValueError, "resource-curves"):
                audit.record(folder, "resource-curves", points, False)

    def test_joint_recount_preserves_incident_and_weights_with_tuple_costs(self):
        # Only native solver calls and the bulk ledgers are replaced. Use the actual paired estimator.
        with TemporaryDirectory() as scratch:
            parent = Path(scratch) / "parent"
            child = Path(scratch) / "child"
            for d in (parent, child):
                (d / "audit").mkdir(parents=True)
                write(d / "design.json", {})
            folder = child / "audit"
            data = {label: None for label in audit.runs()}
            adapters = dict(zip(audit.ARMS, ("p", "c"), strict=True))
            inputs = {
                str(i): dict(origin="alloy4fun" if i < 217 else "synthetic", id=str(i)) for i in range(409)
            }
            traces = {l: dict(candidate="p", stage="model") for l in data}
            parent_claim = dict(
                input_key="0", normalized_candidate="x", arms=traces, pooled_stress="outside_selection"
            )
            publish_rows(parent / "audit/pairs.jsonl.gz", [parent_claim])
            measurements = dict(typed=1, typed_repeats=0, wall_s=1.0, sat_calls=8, cuda_stream_s=0.5)
            prior = dict(adapters=adapters, sources={}, runs={l: dict(**measurements, pairs=1) for l in data})
            write(parent / "audit/summary.json", prior)
            claims = {("0", "x"): traces}
            incidents = [dict(reason="fixture")]
            panel = (inputs, {}, {"0": set()}, data, claims, {}, incidents, adapters)
            metrics = {l: dict(**measurements, pairs=0, by_input={"0": Counter()}) for l in data}
            curves = [{"x": [(3, (0, 0, 0))]}]
            pin = dict(parent={"tensor_sha256": "p"}, training={"tag": "test"})

            def replay(f, ins, refs, acts, surfaces, events, native):
                self.assertEqual(events, incidents)
                return {("0", "x"): "outside_selection"}, {}, []

            with (
                patch.multiple(audit, PARENT=parent, CHILD=child),
                patch.object(audit, "file_hash", return_value="fixture"),
                patch.object(audit, "preflight", return_value=(pin, adapters)),
                patch.object(audit, "ledger", return_value=panel),
                patch.object(audit, "proofs", side_effect=replay),
                patch.object(audit, "previous_vetoes", return_value={("0", "x")}),
                patch.object(audit, "groups_for", return_value={True: [["0"]], False: [["0"]]}),
                patch.object(audit, "count_runs", return_value=(metrics, curves)) as counted,
                patch("builtins.print"),
            ):
                generated = audit.compare(folder, True)
                self.assertEqual(generated, audit.compare(folder, False))
                self.assertEqual(counted.call_args.args[3][("0", "x")], "counterexample")
                self.assertEqual(generated["parent"], pin["parent"])
                self.assertEqual(generated["incidents"], 1)
                self.assertEqual(len(generated["additional_vetoes"]), 1)
                self.assertIn("sft-rlvr minus sft-only", generated["estimates"])
                self.assertEqual(len(list(rows(folder / "per-input.jsonl.gz"))), 6)

    def test_native_publishes_audit_only_and_recount_is_read_only(self):
        with TemporaryDirectory() as scratch:
            study = Path(scratch)
            write(study / "design.json", {"study": "synthetic"})

            def fake_compare(out, native):
                if native:
                    write(out / "summary.json", {"test": True})

            with (
                patch.object(audit, "CHILD", study),
                patch.object(audit, "compare", side_effect=fake_compare),
                patch("builtins.print"),
            ):
                with patch.object(sys, "argv", ["v37_child_audit.py", "--native"]):
                    audit.main()
                    with self.assertRaisesRegex(ValueError, "Already audited"):
                        audit.main()
                self.assertFalse((study / "SHA256SUMS").exists())
                self.assertFalse((study / "README.md").exists())
                manifest = study / "audit/SHA256SUMS"
                before = manifest.read_bytes()
                with patch.object(sys, "argv", ["v37_child_audit.py"]):
                    audit.main()
                    self.assertEqual(manifest.read_bytes(), before)
                    write(study / "audit/summary.json", {"test": False})
                    with self.assertRaisesRegex(ValueError, "Changed file"):
                        audit.main()


if __name__ == "__main__":
    unittest.main()
