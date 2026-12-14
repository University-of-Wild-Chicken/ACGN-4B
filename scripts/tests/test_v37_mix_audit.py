"""Synthetic regression tests for the three-way paired search replay."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_pivot32 import rows, write
from v37_audit_native import publish_rows
import v37_mix_audit as audit
import v37_mix_search as driver


class MixAuditTests(unittest.TestCase):
    def test_only_matched_arms_and_dispatch_restored_after_failure(self):
        plan = audit.runs()
        self.assertEqual(
            plan,
            {
                f"{seed}/{name}": (audit.CHILD.parent / name, seed, name)
                for name in ("sft-only", "sft-rlvr", "sft-mix")
                for seed in (7497, 7498, 7499)
            },
        )
        self.assertEqual(audit.CONTRASTS, [("sft-mix", "sft-only"), ("sft-mix", "sft-rlvr")])
        hooks = ("registration", "registry", "check_protocol")
        original = [getattr(audit.search, h) for h in hooks]

        def interrupted(actual):
            self.assertEqual(actual, plan)
            self.assertEqual([getattr(audit.search, h) for h in hooks], [getattr(driver, h) for h in hooks])
            raise ValueError("interrupted")

        with (
            patch.object(audit, "ledger", side_effect=interrupted),
            self.assertRaisesRegex(ValueError, "interrupted"),
        ):
            audit.joint_ledger(plan)
        self.assertEqual([getattr(audit.search, h) for h in hooks], original)

    def test_component_composite_and_active_weight_receipts(self):
        solos = {"sft-only": "p", "sft-rlvr": "c"}
        prior = dict(adapters=solos, parent=dict(tensor_sha256="parent"), training_stamp="stamp")
        meta = dict(model_metadata=dict(loaded_tensors={"sft-only": "parent", "sft-rlvr": "child"}))
        design = dict(
            parent_manifests=driver.PINS,
            arms={audit.ARM: {}},
            seeds=list(audit.FRESH),
            pair_order=[[audit.ARM] for _ in audit.FRESH],
            draws_per_member=2596,
        )
        digest = driver.digest(solos)
        entry = dict(adapter_sha256=digest, members={a: dict(adapter_sha256=v) for a, v in solos.items()})
        fake = {
            "safetensors.torch": SimpleNamespace(load_file=lambda f, device: "child"),
            "v37_hard_train": SimpleNamespace(parameter_digest=lambda state: state),
        }
        with (
            patch.dict(sys.modules, fake),
            patch.object(audit, "validate") as validate,
            patch.object(audit, "read", side_effect=lambda f: prior if f.name == "summary.json" else meta),
            patch.object(
                audit.child, "preflight", return_value=(dict(parent=prior["parent"], training="stamp"), solos)
            ),
            patch.object(driver, "registration", return_value=design),
            patch.object(driver, "registry", return_value=({audit.ARM: entry}, "stamp")),
            patch.object(driver, "check_protocol") as policy,
        ):
            self.assertEqual(audit.preflight(), (design, {**solos, "sft-mix": digest}))
            validate.assert_any_call(audit.CHILD, audit.CHILD_SEAL)
            self.assertEqual(policy.call_count, 3)
            with patch.dict(entry, adapter_sha256="p"), self.assertRaisesRegex(ValueError, "composite"):
                audit.preflight()
            with (
                patch.dict(entry["members"]["sft-only"], adapter_sha256="c"),
                self.assertRaisesRegex(ValueError, "component"),
            ):
                audit.preflight()
            meta["model_metadata"]["loaded_tensors"]["sft-rlvr"] = "parent"
            with self.assertRaisesRegex(ValueError, "tensors"):
                audit.preflight()

    def test_shared_veto_includes_child_and_prior_archives(self):
        parent = dict(sources={"old": "hash"})
        prior = dict(sources={"old": "hash", "sft-only": audit.child.PARENT_SEAL})
        with (
            patch.object(audit, "read", return_value=parent),
            patch.object(audit.child, "previous_vetoes", return_value={("a", "x")}) as history,
            patch.object(audit, "excluded", return_value={("b", "x")}) as child,
        ):
            veto = audit.previous_vetoes(prior)
            history.assert_called_once_with(parent)
            child.assert_called_once_with([audit.CHILD / "audit/pairs.jsonl.gz"])
            status = {(k, "x"): "passed_all_stress_bounds" for k in "abc"}
            self.assertEqual(len(audit.apply_vetoes(status, veto)), 2)
            self.assertEqual(status[("c", "x")], "passed_all_stress_bounds")
            self.assertTrue(all(status[p] not in audit.PASS for p in veto))
            with self.assertRaisesRegex(ValueError, "lineage"):
                audit.previous_vetoes(parent)

    def test_attribution_prefers_proposal_then_nearest_neural_ancestor(self):
        label = "7498/sft-mix"
        hashes = {"sft-only": "p", "sft-rlvr": "c"}
        draws = []
        for i in range(5192):
            a = audit.SOLOS[i % 2]
            draws.append(
                dict(
                    stage="model",
                    input_key=f"i{i//2}",
                    ordinal=33 + i % 2,
                    generation=dict(policy_arm=a, policy_sha256=hashes[a]),
                )
            )
        first = dict(stage="model", slot=33)
        second = dict(stage="model", slot=34)
        claims = {
            ("i0", "m1"): {label: dict(**first, ancestors=[])},
            ("i0", "m2"): {label: dict(**second, ancestors=[first])},
            ("i0", "symbolic"): {
                label: dict(stage="pivot", slot=36, ancestors=[first, second, dict(stage="pivot", slot=35)])
            },
            ("i0", "root"): {label: dict(stage="root", slot=37, ancestors=[])},
            ("i1", "old"): {"7498/sft-only": dict(**first, ancestors=[])},
        }
        audit.attribute(claims, label, draws, hashes)
        self.assertEqual(
            [t[label]["model_policy"] for t in claims.values() if label in t],
            ["sft-only", "sft-rlvr", "sft-rlvr", None],
        )
        self.assertNotIn("model_policy", claims[("i1", "old")]["7498/sft-only"])
        for bad in [
            draws[1:],
            draws + [draws[0]],
            [{**draws[0], "generation": dict(policy_arm="sft-only", policy_sha256="c")}],
        ]:
            with self.assertRaises(ValueError):
                audit.attribute(claims, label, bad, hashes)

    def test_stale_route_receipt_rejected(self):
        data = {l: (d, None) for l, (d, _, _) in audit.runs().items()}
        with (
            patch.object(driver, "verify_routes", return_value={"neural": {"sft-only": 2596}}),
            patch.object(audit, "read", return_value={"routes": {"neural": {"sft-only": 2595}}}),
            self.assertRaisesRegex(ValueError, "routing receipt"),
        ):
            audit.verify_routes(data, {}, {})

    def setUp(self):
        self.cost = dict(typed=7, typed_repeats=3, sat_calls=16, wall_s=2.25, cuda_stream_s=1.75)
        self.prior = dict(
            runs={l: dict(**self.cost, pairs=1, clean=1) for l in audit.child.runs()},
            sources={},
            parent={},
            training_stamp={},
            parent_design_sha256="p",
            design_sha256="c",
        )
        traces = {l: dict(candidate="good", stage="model") for l in self.prior["runs"]}
        self.original = [
            dict(input_key="0", normalized_candidate=n, pooled_stress=status, arms=traces)
            for n, status in (("a", "passed_all_stress_bounds"), ("b", "counterexample"))
        ]
        self.novelty = [
            dict(
                label=l,
                input_key="0",
                normalized_candidate="a",
                filtered=True,
                strict=True,
                strict_outside=True,
                candidate="good",
                stage="model",
            )
            for l in traces
        ]
        self.claims = {("0", n): deepcopy(traces) for n in ("a", "b")}
        self.status = {("0", "a"): "passed_all_stress_bounds", ("0", "b"): "counterexample"}
        self.flags = ({("0", "good"): True}, {("0", "good"): True})

    def test_closes_recredit_drop_and_spelling_or_quality_changes(self):
        fields = dict(
            prior=self.prior,
            original=self.original,
            novelty=self.novelty,
            claims=self.claims,
            status=self.status,
            metrics=self.prior["runs"],
            flags=self.flags,
        )
        self.assertEqual(audit.check_solos(**fields), [])
        missing = deepcopy(self.claims)
        del missing[("0", "b")]["7497/sft-rlvr"]
        changed = deepcopy(self.claims)
        changed[("0", "a")]["7498/sft-only"]["candidate"] = "alias"
        costs = deepcopy(self.prior["runs"])
        costs["7499/sft-rlvr"]["sat_calls"] += 1
        for delta in [
            dict(claims=missing),
            dict(claims=changed),
            dict(metrics=costs),
            dict(flags=(self.flags[0], {})),
            dict(novelty=self.novelty[:-1]),
            dict(novelty=self.novelty + self.novelty[:1]),
            dict(status={("0", "a"): "counterexample", ("0", "b"): "outside_selection"}),
        ]:
            with self.subTest(change=list(delta)), self.assertRaises(ValueError):
                audit.check_solos(**{**fields, **delta})

    def test_joint_recount_loses_strict_alias_and_preserves_incidents_and_seeds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            child, out = root / "sft-rlvr", root / "sft-mix/audit"
            for d in (child / "audit", child / "comparison", out):
                d.mkdir(parents=True)
            write(child / "audit/summary.json", self.prior)
            publish_rows(child / "audit/pairs.jsonl.gz", self.original)
            publish_rows(child / "comparison/novelty.jsonl.gz", self.novelty)
            data = {l: (root, None) for l in audit.runs()}
            inputs = {
                str(i): dict(id=str(i), origin="alloy4fun" if i < 217 else "synthetic") for i in range(409)
            }
            adapters = dict(zip(audit.ARMS, ("p", "c", "mix"), strict=True))
            mixed = {
                l: dict(candidate="new", stage="model", model_policy="sft-rlvr")
                for l in data
                if l.endswith("/sft-mix")
            }
            self.claims[("0", "a")]["7498/sft-mix"] = dict(
                candidate="alias", stage="model", model_policy="sft-only"
            )
            self.claims[("0", "c")] = mixed
            incidents = [dict(reason="fixture")]
            panel = (inputs, {}, {"0": set()}, data, self.claims, {}, incidents, adapters)
            metrics = {}
            curves = []
            for label in data:
                by_input = {k: Counter() for k in inputs}
                count = int(label in mixed)
                by_input["0"].update(pairs=count, clean=count)
                metrics[label] = dict(**self.cost, pairs=count, clean=count, by_input=by_input)
                curves.append(dict(label=label, cost=[(2.0, (count, count, count))]))

            def replay(folder, ins, refs, claims, surfaces, events, native):
                self.assertEqual(events, incidents)
                # Mixture brings a refuting alias for a. Earlier archives have already excluded b.
                return (
                    {
                        ("0", "a"): "counterexample",
                        ("0", "b"): "outside_selection",
                        ("0", "c"): "outside_selection",
                    },
                    {},
                    [],
                )

            with (
                patch.multiple(audit, CHILD=child, MIX=out.parent),
                patch.object(audit, "preflight", return_value=({}, adapters)),
                patch.object(audit, "file_hash", return_value="hash"),
                patch.object(audit, "previous_vetoes", return_value={("0", "b")}),
                patch.object(audit, "joint_ledger", return_value=panel),
                patch.object(audit, "proofs", side_effect=replay),
                patch.object(audit, "verify_routes", return_value={"7497/sft-mix": {"switches": 4783}}),
                patch.object(audit, "count_runs", return_value=(metrics, curves)),
                patch.object(audit, "independent_flags", return_value=({}, {})),
                patch.object(audit, "groups_for", return_value={True: [["0"]], False: [["0"]]}),
                patch("builtins.print"),
            ):
                report = audit.compare(out, True)
                self.assertEqual(report, audit.compare(out, False))
                self.assertEqual(report["incidents"], 1)
                self.assertEqual(report["verdicts"]["counterexample"], 2)
                self.assertEqual(len(report["additional_vetoes"]), 1)
                self.assertEqual(len(report["new_solo_vetoes"]), 6)
                self.assertTrue(all(r["strict_outside"] for r in report["new_solo_vetoes"]))
                for a, b in audit.CONTRASTS:
                    self.assertEqual(report["estimates"][f"{a} minus {b}"]["pairs"]["per_seed"], [1, 1, 1])
                self.assertEqual(len(list(rows(out / "per-input.jsonl.gz"))), 409 * 9)
                self.assertEqual(len(list(rows(out / "pairs.jsonl.gz"))), 3)
                del metrics["7499/sft-mix"]["by_input"]["408"]
                with self.assertRaisesRegex(ValueError, "input or run"):
                    audit.compare(out, False)

    def test_only_publish_fresh_audit_and_verify_seal_on_recount(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def compare(out, native):
                if native:
                    write(out / "summary.json", dict(runs=9))

            with (
                patch.object(audit, "MIX", root),
                patch.object(audit, "compare", side_effect=compare),
                patch("builtins.print"),
            ):
                with patch.object(sys, "argv", ["v37_mix_audit.py", "--native"]):
                    audit.main()
                    with self.assertRaisesRegex(ValueError, "Already audited"):
                        audit.main()
                self.assertFalse((root / "SHA256SUMS").exists())
                out = root / "audit"
                seal = (out / "SHA256SUMS").read_bytes()
                with patch.object(sys, "argv", ["v37_mix_audit.py"]):
                    audit.main()
                    self.assertEqual(seal, (out / "SHA256SUMS").read_bytes())
                    write(out / "summary.json", dict(runs=8))
                    with self.assertRaisesRegex(ValueError, "Changed file"):
                        audit.main()


if __name__ == "__main__":
    unittest.main()
