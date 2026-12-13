"""Pure, synthetic tests for conservative symbolic inventory construction."""

from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_expanded_support as s


def digest(value):
    return sha256(value.encode()).hexdigest()


def simulated_normal(context, text):
    if text == "bad":
        return dict(normalized_candidate=None, error="Type error")
    n = digest(text.replace("alias", "good"))
    return dict(normalized_candidate=n, ast=digest(text), sat_queries=0)


class SupportTests(unittest.TestCase):
    def test_two_hops_and_complete_fallback(self):
        def expand(context, source):
            if source == "source":
                return [(x, "rule") for x in ("bad", "long", "good", "alias")]
            self.assertIn(source, ("good", "alias"))
            return [("child-of-" + source, "child"), ("long-leaf", "long")]

        def variations(parent, limit):
            self.assertEqual(limit, 32)
            self.assertIn(parent, ("good", "alias"))
            return ["mutation-" + parent]

        row = dict(context="test", source="source", input_key="key", id="id", origin="synthetic")
        menu = dict(uniform32=list("abcd"), keys={k: digest(k) for k in "abcde"})
        fits = lambda t: not t.startswith("long")
        with patch.object(s.expert, "expansions", expand), patch.object(
            s.expert, "proposal_candidates", variations
        ):
            proof, support = s.enumerate_input(row, menu, fits, simulated_normal)
            self.assertEqual(proof["eligible_roots"], ["alias", "good"])
            self.assertEqual(support["untyped"], 1)
            self.assertEqual(support["roots"], sorted([digest("good"), digest("long")]))
            self.assertIn("child-of-alias", proof["surfaces"])
            self.assertIn("mutation-good", proof["surfaces"])
            self.assertIn(digest("long-leaf"), support["keys"])
            self.assertIn(digest("e"), support["keys"])
            self.assertNotIn("d", proof["surfaces"])
            self.assertIn("not (not (source))", proof["surfaces"])
            self.assertEqual(support, s.rebuild(row, menu, proof, fits))
            proof["surfaces"].pop("mutation-good")
            with self.assertRaises(ValueError):
                s.rebuild(row, menu, proof, fits)

    def test_actual_scheduler_cannot_attempt_third_hop(self):
        def expand(context, source):
            return (
                [(source + "-child", "child")]
                if source != "root"
                else [(f"root{i}", "rule") for i in range(9)]
            )

        def variations(parent, limit):
            return [parent + "-variant"]

        row = dict(context="test", source="root", input_key="key", id="id", origin="synthetic")
        menu = dict(uniform32=["fall"], keys={"fall": digest("fall")})
        with patch.object(s.expert, "expansions", expand), patch.object(
            s.expert, "proposal_candidates", variations
        ):
            proof, _ = s.enumerate_input(row, menu, lambda t: True, simulated_normal)
            # Vary slot outcomes to exercise alias skipping and early stopping.
            for stride in (1, 2, 3, 6, 7, 20):

                def submit(candidate, rule, parent, seed, slot):
                    return dict(candidate=candidate, status="verified" if slot % stride == 0 else "rejected")

                attempted = s.expert.explore(row, menu, [], lambda t: True, submit)
                self.assertTrue({d["candidate"] for d in attempted} <= proof["surfaces"].keys())

    def test_retain_exact_unresolved_keys(self):
        result = dict(
            ast_sha256=digest("surface"),
            normalized_sha256=digest("returned"),
            sat_queries=2,
            unresolved_obligations=["missing"],
        )
        response = s.normalize("context", "surface", SimpleNamespace(normalize=lambda *args: result))
        self.assertEqual(response["normalized_candidate"], digest("returned"))
        self.assertEqual(response["unresolved_obligations"], ["missing"])

    def test_fail_closed_on_worker_error(self):
        def worker(detail):
            def error(context, text):
                raise RuntimeError(
                    f"Cannot normalize resolved formula {text!r} in {context!r}: " + repr({"error": detail})
                )

            return SimpleNamespace(normalize=error)

        self.assertIsNone(s.normalize("context", "bad", worker("Syntax error\nmore"))["normalized_candidate"])
        with self.assertRaises(RuntimeError):
            s.normalize("context", "bad", worker("java.lang.StackOverflowError"))

    def test_control_crosscheck_identifies_only_unattempted_final_tails(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            s.publish_rows(
                path / "surfaces.jsonl.gz",
                [dict(input_key="k", surfaces={"second": dict(normalized_candidate="yes")})],
            )
            parent = dict(
                input_key="k",
                candidate="second",
                normalized_candidate="yes",
                root=False,
                attempted=True,
                status="verified",
                paths=[],
            )
            tail = dict(
                input_key="k",
                candidate="third",
                normalized_candidate="tail",
                root=False,
                attempted=False,
                status="unscored",
                paths=[dict(stage="pivot", parent="second")],
            )
            for i, records in enumerate(
                (
                    [parent, tail],
                    [parent, dict(tail, attempted=True)],
                    [dict(parent, root=True), tail],
                    [dict(parent, normalized_candidate="drift")],
                )
            ):
                control = path / str(i)
                control.mkdir()
                s.publish_rows(control / "generated.jsonl.gz", records)
                s.seal(control)
                if i == 0:
                    self.assertEqual(s.compare_control(path, control)["unattempted_third_hop_spellings"], 1)
                else:
                    with self.assertRaises(ValueError):
                        s.compare_control(path, control)


if __name__ == "__main__":
    unittest.main()
