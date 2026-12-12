"""Pure synthetic tests. No corpus, solver or adapter is used."""

from contextlib import nullcontext
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_hard_screen as screen


def example():
    return dict(
        input_key="key",
        source="input",
        source_norm="src",
        source_ast="ast",
        teacher_keys=["t1", "t2"],
        origin="alloy4fun",
        id="id",
    )


def draw(slot, label, parent=0, hit=True):
    return dict(
        ordinal=slot,
        normalized_candidate=label,
        candidate=label,
        parent_slot=parent,
        parent_depth=1 if parent else 0,
        verification={},
        stage="pivot" if parent else "root",
        id="id",
        input_key="key",
        reason="discovery" if hit else "candis",
        typed=True,
        status="BOUNDED_EQUIVALENT",
        discovery=hit,
        possible_discovery=False,
        exclude_body=hit,
    )


def record(*attempts):
    keys = dict(input="src", a="a", alias="a", b="b", c="c", t1="t1", t2="t2", malformed=None)
    menu = dict(input_key="key", id="id", raw=list(keys), keys=keys, uniform32=["a", "c"], raw_unresolved=[])
    return dict(input_key="key", menu=menu, draws=list(attempts), supplement=[])


def outcomes(**verdicts):
    return {("key", label): dict(outcome=v) for label, v in verdicts.items()}


PASS = "outside_selection"
FAIL = "counterexample"


class TrainingScreen(unittest.TestCase):
    def test_all_teachers_and_aliases(self):
        row = record(draw(1, "a", hit=False))
        rest = screen.remaining(example(), row["menu"], row["draws"])
        self.assertEqual(
            [(d["candidate"], d["selection"]) for d in rest],
            [("alias", "fresh_spelling_of_seen_key"), ("b", "fresh_key"), ("c", "fresh_key")],
        )
        self.assertFalse(rest[0]["in_uniform32"])

    def test_pivot_must_leave_full_menu(self):
        row = record(draw(1, "a"), draw(2, "b", 1))
        checked = outcomes(a=PASS, b=PASS)
        item, pairs, _ = screen.characterize(example(), row, checked)
        self.assertEqual(item["status"], "easy")
        self.assertFalse(pairs[1]["multihop"])
        row["draws"].append(draw(3, "z", 2))
        checked.update(outcomes(z=PASS))
        item, pairs, _ = screen.characterize(example(), row, checked)
        self.assertEqual((item["status"], item["multihop_pairs"]), ("multihop", 1))
        self.assertEqual(pairs[-1]["parent_candidate"], "b")
        row["menu"]["raw_unresolved"].append("unresolved")
        self.assertEqual(screen.characterize(example(), row, checked)[0]["status"], "easy")

    def test_veto_ancestry_and_reserve(self):
        row = record(draw(1, "a"), draw(2, "z", 1))
        checked = outcomes(a=FAIL, z=PASS)
        item, pairs, _ = screen.characterize(example(), row, checked)
        self.assertEqual(item["status"], "easy")
        self.assertEqual([p["candidate"] for p in pairs], ["z"])
        self.assertFalse(screen.reserve_inputs([row], checked))
        checked.update(outcomes(z=FAIL))
        self.assertEqual(screen.reserve_inputs([row], checked), [row])
        self.assertEqual(screen.characterize(example(), row, checked)[0]["status"], "dead")
        prefix = screen.warm_history(example(), row)["events"]
        self.assertTrue(all(not x["discovery"] and not x["exclude_body"] for x in prefix))
        self.assertEqual(prefix[1]["screen_stage"], "pivot")

    def test_duplicate_spelling_and_pool_veto(self):
        row = record()
        row["supplement"] = [
            dict(candidate=t, normalized_candidate="a", decision="verified", scope3={})
            for t in ("a", "alias")
        ]
        item, pairs, _ = screen.characterize(example(), row, outcomes(a=PASS, alias=PASS))
        self.assertEqual((item["status"], len(pairs)), ("easy", 1))
        item, pairs, _ = screen.characterize(example(), row, outcomes(a=PASS, alias=FAIL))
        self.assertEqual((item["status"], pairs), ("dead", []))

    def test_input_and_both_teachers_never_pass(self):
        for key in ("src", "t1", "t2"):
            with self.assertRaises(ValueError):
                screen.characterize(example(), record(draw(1, key)), outcomes(**{key: PASS}))

    def test_split_gate_precedes_read(self):
        with patch.object(screen.embargo, "check", side_effect=RuntimeError("stop")), patch.object(
            screen, "rows"
        ) as read:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                screen.load_curriculum()
            read.assert_not_called()

    def test_timeout_attempts_retained(self):
        events = []
        with patch.object(screen.native.Verifier, "score", return_value={"status": "TIMEOUT"}), patch.object(
            screen.native.transfer_check.Worker, "one", return_value={"status": "ERROR"}
        ), screen.trace_failures(events):
            screen.native.Verifier.score(SimpleNamespace(), "declarations", "source", "test")
            screen.native.transfer_check.Worker.one(SimpleNamespace(), {"scope": 5})
        self.assertEqual([e["kind"] for e in events], ["strict", "transfer"])

    def test_full_shard_with_stubbed_negative_solver(self):
        def negative(context, source, candidate):
            return dict(
                status="COUNTEREXAMPLE",
                syntax_reward=0.1,
                reward=0.1,
                typed=True,
                accepted=False,
                correctness_reward=0,
                candidate_ast_sha256=candidate,
                source_ast_sha256="ast",
            )

        def normalize(context, candidate):
            return dict(normalized_sha256=candidate, ast_sha256=candidate)

        def audit(directory, *args):
            for f in ("bounded", "stress"):
                screen.PUBLISH(directory / (f + ".jsonl.gz"), [])

        def meter(tmp, release):
            Path(tmp, "observations").mkdir()
            return nullcontext(lambda: dict(sat_calls=3))

        norm = SimpleNamespace(normalize=normalize)
        strict = SimpleNamespace(score=negative, classes="stub", source_root="stub", timeout=60)
        batch = [dict(example(), context="sig S0 {}", source="some S0", members=["one"])]
        with tempfile.TemporaryDirectory() as tmp, patch.object(screen.cpu, "BUILD", Path(tmp)), patch.object(
            screen.native, "workers", return_value=nullcontext((norm, strict, None))
        ), patch.object(screen.native, "check_native", audit), patch.object(screen, "meter", meter):
            out = Path(tmp, "shard")
            cost = screen.run_shard(out, batch, "pin")
            self.assertEqual(cost["inputs"], 1)
            [row], checked = screen.read_shard(out, batch, "pin")
            self.assertEqual(len(row["draws"]), 32)
            self.assertEqual(checked, {})
            self.assertEqual(screen.run_shard(out, batch, "pin"), cost)
            with self.assertRaises(ValueError):
                screen.run_shard(out, batch, "different pin")
            (out / "partial.json").touch()
            with self.assertRaises(ValueError):
                screen.run_shard(out, batch, "pin")

    def test_replay_requires_exact_canonical_digests(self):
        from fullmenu406_verify import digest_tree

        src, dst = ["source"], ["output"]
        h1, h2 = digest_tree(src), digest_tree(dst)
        r = dict(example(), source_ast=h1)
        d = draw(1, "a")
        row = record(d)

        def equivalent(scope):
            return dict(
                solver="sat4j",
                scope=scope,
                bitwidth=3 if scope == 3 else 4,
                maxseq=scope,
                positive_sat=True,
                negative_sat=True,
                counterexample=False,
                status="BOUNDED_EQUIVALENT",
            )

        verdict = dict(
            **equivalent(3),
            typed=True,
            accepted=True,
            rewarder_score=1,
            correctness_reward=1,
            source_ast_sha256=h1,
            candidate_ast_sha256=h2,
            source_canonical="a" * 64,
            candidate_canonical="b" * 64,
            canonical_equal=False,
            command_rules=[],
            pipeline=screen.native.PIPELINE
        )
        d["verification"] = verdict
        case = dict(
            input_key="key",
            candidate="a",
            normalized_candidate="a",
            unresolved=[],
            scope3=verdict,
            scopes4_5=[equivalent(4), equivalent(5)],
            claims=screen.claims([row])["key", "a"]["claims"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            screen.PUBLISH(folder / "bounded.jsonl.gz", [case])
            screen.PUBLISH(
                folder / "stress.jsonl.gz",
                [
                    dict(
                        input_key="key",
                        candidate="a",
                        normalized_candidate="a",
                        source_tree=src,
                        candidate_tree=dst,
                        checks=[],
                    )
                ],
            )
            result = screen.adjudicate(folder, {"key": r}, [row], run=False)
            self.assertEqual(result["key", "a"]["outcome"], PASS)
            d["verification"] = dict(verdict, candidate_canonical="c" * 64)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                screen.adjudicate(folder, {"key": r}, [row], run=False)

    def test_shards_are_disjoint(self):
        parts = screen.shard_inputs({str(i): i for i in range(75)})
        self.assertEqual(sorted(n for batch in parts for n in batch), list(range(75)))
        self.assertEqual(max(map(len, parts)) - min(map(len, parts)), 1)


if __name__ == "__main__":
    unittest.main()
