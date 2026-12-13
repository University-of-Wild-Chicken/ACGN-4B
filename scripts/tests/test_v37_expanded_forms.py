"""Synthetic tests for archival candidate identity and canonical-form coverage."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v37_expanded_forms as forms

R = dict(input_key="k", source_ast="a" * 64, id="human", origin="alloy4fun")
OK = dict(
    status="OK",
    pipeline=forms.PIPELINE,
    source_ast_sha256="a" * 64,
    candidate_ast_sha256="b" * 64,
    source_canonical="c" * 64,
    candidate_canonical="d" * 64,
)


def item(text="x", response=OK):
    return forms.classify(R, text, ["e" * 64, "b" * 64, 1], response)


class CanonicalEvidence(unittest.TestCase):
    def test_union_retains_each_spelling(self):
        group = {}
        forms.insert(group, "x", "a" * 64, None, 4)
        forms.insert(group, "x", "a" * 64, "b" * 64, 1)
        forms.insert(group, "x", "a" * 64, "b" * 64, 2)
        forms.insert(group, "alias", "a" * 64, "c" * 64, 1)
        self.assertEqual(group, {"x": ["a" * 64, "b" * 64, 7], "alias": ["a" * 64, "c" * 64, 1]})
        with self.assertRaises(ValueError):
            forms.insert(group, "alias", "a" * 64, "d" * 64, 1)
        with self.assertRaises(ValueError):
            forms.insert(group, "x", None, None, 4)

    def test_partial_input_cannot_earn_novelty(self):
        d = item()
        alias = item("alias")
        merged = forms.all_forms(R, [d, alias])
        self.assertTrue(merged["complete"])
        self.assertEqual(merged["typed_spellings"], 2)
        self.assertEqual(merged["canonical_keys"], ["d" * 64])
        for failure in (
            dict(status="PREPARATION_FAILED"),
            dict(status="TIMEOUT"),
            dict(OK, source_ast_sha256="0" * 64),
            dict(OK, candidate_ast_sha256="1" * 64),
            dict(OK, pipeline="unexpected"),
            dict(OK, source_canonical="2" * 64),
        ):
            group = forms.all_forms(R, [d, item("other", failure)])
            self.assertFalse(group["complete"])
            self.assertTrue(group["failures"])

    def test_exact_overlap_not_shared_normalized_key(self):
        def audit(folder):
            d = {
                "input_key": "k",
                "normalized_candidate": "e" * 64,
                "scope3": dict(OK, accepted=True),
                "claims": {"7497/hard-b": [], "7498/hard-b": []},
            }
            folder.mkdir(parents=True)
            forms.publish(
                folder / "bounded.jsonl.gz", [dict(d, candidate="x"), dict(d, candidate="not recorded")]
            )
            forms.seal(folder)

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            forms.publish(out / "spellings.jsonl.gz", [item(), item("new")])
            other = out / "hard"
            audit(other)
            report = forms.compare_audit(out, other)
            self.assertEqual((report["accepted"], report["shared"], report["matched_hard-b"]), (2, 1, 1))
            self.assertFalse(report["failures"])
            forms.publish(out / "spellings.jsonl.gz", [item(response=dict(OK, candidate_canonical="0" * 64))])
            self.assertEqual(forms.compare_audit(out, other)["mismatch"], 1)
            control = out / "expanded"
            audit(control / "shards" / "00" / "audit")
            (control / "SHA256SUMS").write_text("")
            with self.assertRaisesRegex(ValueError, "Uncovered expanded-control"):
                forms.compare_audit(out, control)

    def test_sat_acceptance_without_native_form_is_never_a_match(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            audit = out / "hard"
            audit.mkdir()
            native = dict(
                input_key="k",
                candidate="x",
                normalized_candidate="e" * 64,
                scope3=dict(
                    accepted=True,
                    canonical_status="CANONICAL_ERROR",
                    pinned_candis_error=dict(status="CANONICAL_ERROR"),
                ),
                claims={"7497/hard-b": []},
            )
            forms.publish(audit / "bounded.jsonl.gz", [native])
            forms.seal(audit)
            forms.publish(out / "spellings.jsonl.gz", [item("other")])
            result = forms.compare_audit(out, audit)
            self.assertEqual(result["missing_reference_by_input"], {"k": 1})
            self.assertEqual(result["shared"], 0)
            forms.publish(out / "spellings.jsonl.gz", [item()])
            result = forms.compare_audit(out, audit)
            self.assertEqual((result["shared"], result["mismatch"]), (1, 1))
            self.assertTrue(result["failures"])

    def test_helper_binds_original_module_and_profile_without_command_calls(self):
        verifier = (forms.ROOT / "rl/equality_explorer/EqualityVerifier.java").read_text()
        helper = forms.JAVA.read_text()

        def block(code, start, end):
            return " ".join(code[code.index(start) : code.index(end, code.index(start)) + len(end)].split())

        for start, end in (
            ("private static final int SCOPE", 'Int, " + SCOPE + " seq\\n";'),
            ("String prefix = context", '"run { not " + LEFT + "[] }" + BOUNDS;'),
            (
                "var profile = AlloySemanticProfileFactory",
                "prepare(forest.get(visitor.getForestId(RIGHT)), profile);",
            ),
        ):
            self.assertEqual(block(verifier, start, end), block(helper, start, end))
        for forbidden in (
            "execute_command(",
            "Rewarder.",
            "compareSourceCommands(",
            ".equivalentTo(",
            ".solve(",
        ):
            self.assertNotIn(forbidden, helper)


if __name__ == "__main__":
    unittest.main()
