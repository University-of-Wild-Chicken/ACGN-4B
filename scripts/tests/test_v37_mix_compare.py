"""Small CPU fixtures for the joint matched-mixture comparison."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_mix_compare as mix


def fixture():
    return {
        f"{s}/{a}": {m: set() for m in (mix.ANY, mix.PRIMARY, mix.DIRECT, mix.DESC)}
        for s in mix.FRESH
        for a in mix.ARMS
    }


def discovery(k, n, label="7497/sft-mix", direct=True):
    return dict(
        input_key=k,
        normalized_candidate=n,
        label=label,
        stage="model" if direct else "pivot",
        candidate=n,
        origin="alloy4fun",
        direct=direct,
        surviving=True,
        strict_outside=True,
        strict_direct_outside=direct,
        strict_descendant_outside=not direct,
    )


class MixtureTests(unittest.TestCase):
    def test_paired_human_coverage_and_synthetic_siblings(self):
        sets = fixture()
        for seed in mix.FRESH:
            model = sets[f"{seed}/sft-mix"]
            solo = sets[f"{seed}/sft-only"]
            model[mix.PRIMARY] |= {("h", "a"), ("h", "b"), ("synthetic", "x")}
            model[mix.DIRECT] |= {("h", "a"), ("synthetic", "x")}
            model[mix.DESC].add(("h", "b"))
            model[mix.ANY] |= model[mix.PRIMARY] | {("u", "z")}
            solo[mix.PRIMARY].add(("h", "a"))
            solo[mix.ANY] |= solo[mix.PRIMARY]
        sets["7499/sft-rlvr"][mix.ANY].add(("u", "new"))
        clusters = {False: [["h", "synthetic"], ["u"]], True: [["h"], ["u"]]}
        with patch.object(mix, "groups_for", return_value=clusters):
            estimates = mix.paired(sets, {}, {"h", "u"}, {"h"})
        label = estimates["sft-mix minus sft-only"]
        self.assertEqual(label[mix.PRIMARY], dict(mean=2, per_seed=[2] * 3, paired95=[0, 4], parents=2))
        self.assertEqual(label[mix.PRIMARY + "_humans"]["per_seed"], [0] * 3)
        self.assertEqual(label[mix.ANY + "_humans"]["per_seed"], [1] * 3)
        self.assertEqual(label[mix.DESC + "_humans"]["mean"], 1)
        other = estimates["sft-mix minus sft-rlvr"]
        self.assertEqual(other[mix.ANY + "_humans"]["per_seed"], [2, 2, 1])
        self.assertEqual(other[mix.PRIMARY + "_humans"]["mean"], 1)
        self.assertEqual(other["strict_additional_humans"]["mean"], 0)

    def test_union_overlap_counts_unfiltered_solo_evidence(self):
        sets = fixture()
        sets["7497/sft-only"][mix.PRIMARY].add(("h", "a"))
        sets["7497/sft-only"][mix.ANY].add(("h", "a"))
        sets["7498/sft-rlvr"][mix.ANY].add(("z", "b"))
        sets["7497/sft-mix"][mix.PRIMARY] |= {("h", "a"), ("z", "b"), ("q", "c")}
        sets["7497/sft-mix"][mix.ANY] |= sets["7497/sft-mix"][mix.PRIMARY]
        sets["7499/sft-mix"][mix.PRIMARY].add(("h", "a"))
        sets["7499/sft-mix"][mix.ANY].add(("h", "a"))
        result = mix.overlap(mix.pools(sets), {"h", "z", "q"})
        row = result["combined_solo"][mix.PRIMARY]
        self.assertEqual((row["shared"], row["mix_only"], row["mix_absent_from_any_solo"]), (1, 2, 1))
        self.assertEqual((row["mix_only_humans"], row["mix_humans_absent_from_any_solo"]), (2, 1))
        self.assertEqual(result["sft-only"][mix.PRIMARY]["mix_absent_from_any_solo"], 2)

    def test_joint_veto_cannot_add_drop_or_reassign_solo_spellings(self):
        old = [
            discovery("a", "one", "7497/sft-only"),
            discovery("a", "one", "7498/sft-rlvr"),
            discovery("b", "one", "7498/sft-rlvr"),
        ]
        veto = {("a", "one")}
        valid = [dict(old[-1], prior_hit=False), discovery("mix", "extra")]
        result = mix.check_solos(old, valid, veto)
        self.assertEqual(result["sft-rlvr"], dict(checked=1, vetoed=1))
        for rows in [valid + old[:1], [], [dict(old[-1], candidate="changed")], valid + valid]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                mix.check_solos(old, rows, veto)

    def test_canonical_support_dedup_and_incomplete_inputs(self):
        label = "7497/sft-mix"
        records = [
            discovery("a", "first", direct=False),
            discovery("a", "second"),
            discovery("a", "known"),
            discovery("b", "incomplete"),
        ]
        digest = "c" * 64
        keys = {
            ("a", "first"): digest,
            ("a", "second"): digest,
            ("a", "known"): "d" * 64,
            ("b", "incomplete"): digest,
        }
        obs = {"a": {"d" * 64}, "b": set()}
        sets, selected = mix.canonical_sets(records, keys, {"a"}, obs, obs)
        self.assertEqual(sets[label][mix.PRIMARY], {("a", digest)})
        self.assertEqual(sets[label][mix.PRIMARY], sets[label][mix.DIRECT])
        self.assertEqual(sets[label][mix.DESC], set())
        self.assertEqual([r["different_support_form"] for r in selected], [True, True, False, False])
        keys["b", "incomplete"] = None
        with self.assertRaises(ValueError):
            mix.canonical_sets(records, keys, {"a"}, obs, obs)

    def test_mixture_credit_is_by_run_not_global(self):
        labels = ["7497/sft-mix", "7498/sft-mix"]
        records = [discovery("a", "key", labels[0]), discovery("a", "key", labels[1], direct=False)]
        trace = dict(
            input_key="a",
            normalized_candidate="key",
            arms={label: dict(model_policy=a) for label, a in zip(labels, mix.SOLO)},
        )
        counts = mix.mixture_credit(records, [trace])
        self.assertEqual(counts[labels[0]]["sft-only"][mix.DIRECT], 1)
        self.assertEqual(counts[labels[1]]["sft-rlvr"][mix.DESC], 1)
        self.assertEqual([r["model_policy"] for r in records], list(mix.SOLO))
        trace["arms"][labels[0]]["model_policy"] = None
        with self.assertRaises(ValueError):
            mix.mixture_credit(records, [trace])

    def test_resource_caps_include_equality(self):
        curves = []
        for seed in mix.FRESH:
            for a, limit in zip(mix.ARMS, (4, 5, 3)):
                curves.append(
                    dict(
                        label=f"{seed}/{a}",
                        total={x: limit for x in mix.AXES},
                        strict_outside={x: [(3, []), (limit, [])] for x in mix.AXES},
                    )
                )
        for c in mix.caps(curves).values():
            self.assertEqual(c["cap"], 3)
            self.assertEqual(c["means"], dict(zip(mix.ARMS, (1, 1, 2))))

    def test_nine_ledgers_use_same_exclusions_and_retain_zero_baselines(self):
        from contextlib import ExitStack
        from v37_audit_native import publish_rows

        with TemporaryDirectory() as d, ExitStack() as stack:
            audit = Path(d) / "audit"
            audit.mkdir()
            prior = Path(d) / "prior"
            prior.mkdir()
            (prior / "audit").mkdir()
            publish_rows(prior / "audit/pairs.jsonl.gz", [])
            publish_rows(prior / "pairs.jsonl.gz", [])
            publish_rows(prior / "novelty.jsonl.gz", [])
            inventory = dict(conservative=162918)
            mix.write(prior / "summary.json", dict(inventory=inventory))
            controls = [
                dict(
                    input_key="h",
                    normalized_candidate=n,
                    origin="alloy4fun",
                    outside_full_root_menu=True,
                    pooled_stress="counterexample" if n == "vetoed" else "outside_selection",
                    arms={
                        "7497/sft-mix": dict(
                            model_policy="sft-only", candidate=n, stage="model", ancestors=[]
                        )
                    },
                )
                for n in ("eligible", "queued", "vetoed")
            ]
            publish_rows(audit / "pairs.jsonl.gz", controls)
            plan = {f"{s}/{a}": (Path(d), s, a) for s in mix.FRESH for a in mix.ARMS}
            summary = {}
            for label in plan:
                n = 2 if label == "7497/sft-mix" else 0
                summary[label] = dict(
                    pairs=n,
                    clean=n,
                    human_hits=int(bool(n)),
                    wall_s=3,
                    cuda_stream_s=3 + 1e-12,
                    sat_calls=7,
                )
            mix.write(audit / "summary.json", dict(runs=summary, new_solo_vetoes=[]))
            flags = {("h", n): True for n in ("eligible", "queued")}

            def measured(folder, selected):
                self.assertLessEqual(set(selected), {("h", "eligible")})
                costs = dict(slots=20768, wall_s=3, cuda_stream_s=3, sat_calls=7, reserved_gpu_s=3)
                return {axis: [(1, [])] * len(selected) for axis in mix.AXES}, costs

            for obj, name in [
                (mix.child, "OUT"),
                (mix.child, "PARENT"),
                (mix.scoring, "OUT"),
                (mix.scoring, "GEN"),
            ]:
                stack.enter_context(patch.object(obj, name, prior))
            stack.enter_context(
                patch.object(
                    mix.scoring, "inventory", return_value=(set(), {("h", "queued")}, set(), inventory)
                )
            )
            stack.enter_context(
                patch.object(mix.scoring, "independent_flags", return_value=(flags, flags))
            )
            stack.enter_context(patch.object(mix, "measured_run", side_effect=measured))
            stack.enter_context(
                patch.object(mix, "groups_for", return_value={True: [["h"]], False: [["h"]]})
            )
            result, ledger, curves = mix.normalized(
                plan, audit, {"h": dict(origin="alloy4fun")}, {"h"}, set(), {("h", "vetoed")}
            )
            self.assertEqual(len(curves), 9)
            self.assertEqual(len(ledger), 2)
            self.assertEqual(
                result["paired"]["sft-mix minus sft-only"][mix.PRIMARY]["per_seed"], [1, 0, 0]
            )
            self.assertEqual(result["unions"]["sft-mix"][mix.ANY]["pairs"], 2)
            self.assertEqual(result["unions"]["sft-mix"][mix.PRIMARY]["human_inputs"], 1)

    def test_synthetic_publication_and_read_only_recount(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "comparison"

            def fake(folder, publish):
                data = folder / "receipt"
                if publish:
                    data.write_text("synthetic")
                self.assertEqual(data.read_text(), "synthetic")

            with patch.object(mix, "MIX", Path(d)), patch.object(mix, "OUT", out), patch.object(
                mix, "compare", side_effect=fake
            ), patch.object(sys, "argv", ["mix"]):
                with self.assertRaises(FileNotFoundError):
                    mix.main()
                sys.argv.append("--publish")
                mix.main()
                with self.assertRaisesRegex(ValueError, "Already published"):
                    mix.main()
                sys.argv.pop()
                mix.main()
                (out / "receipt").write_text("changed")
                with self.assertRaisesRegex(ValueError, "Changed file"):
                    mix.main()


if __name__ == "__main__":
    unittest.main()
