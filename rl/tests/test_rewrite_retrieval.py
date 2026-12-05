from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl.equality_explorer.rewrite_retrieval import (
    RewriteIndex, contextual_key, make_entry, structural_features, validate_entry, write_bank)


def digest(text):
    return sha256(text.encode()).hexdigest()


def record(source, group, suffix="0"):
    row = dict(id=group, context="sig S" + suffix + " {}", source=source, group=group,
               origin="alloy4fun", split="train")
    row["input_key"] = contextual_key(row)
    return row


def verified(row, unresolved=()):
    src = dict(ast_sha256=digest("raw src"), normalized_sha256=digest("src"))
    dst = dict(ast_sha256=digest("raw dst"), normalized_sha256=digest("dst"))
    v = dict(accepted=True, status="BOUNDED_EQUIVALENT", typed=True, syntax_reward=.1, correctness_reward=1,
             reward=1.1, rewarder_score=1, positive_sat=True, negative_sat=True, counterexample=False,
             scope=3, bitwidth=3, maxseq=3, solver="sat4j", canonical_equal=False, command_rules=[],
             source_ast_sha256=src["ast_sha256"], candidate_ast_sha256=dst["ast_sha256"],
             source_canonical=digest("canon src"), candidate_canonical=digest("canon dst"))
    larger = [dict(scope=k, bitwidth=4, status="BOUNDED_EQUIVALENT", positive_sat=True,
                   negative_sat=True, counterexample=False, solver="sat4j") for k in (4,5)]
    return make_entry(row, "some S0", source_norm=src, candidate_norm=dst, teacher_keys=[digest("teacher")],
                      verification=v, checks=larger, unresolved_menu=unresolved, menu_keys=[digest("in menu")],
                      provenance=[dict(kind="test", ordinal=1)])


class RetrievalTests(unittest.TestCase):
    def test_alpha_renaming_query_and_structural_self_exclusions(self):
        q = record("(some S0)", "q")
        renamed = record("(some S28)", "q", "28")
        other = record("(no S0)", "other")
        # Same predicate shape in a genuinely different context still cannot become a hint.
        same_shape = record("(some S49)", "other2", "49")
        same_shape["context"] += " sig S50 in S49 {}"
        same_shape["input_key"] = contextual_key(same_shape)
        same_group = record("(one S0)", "q")
        entries = [verified(r) for r in (q,same_group,same_shape,other)]
        index = RewriteIndex(entries)
        self.assertEqual(structural_features(q), structural_features(renamed))
        self.assertEqual(q["input_key"], renamed["input_key"])
        hits = index.search(q)
        self.assertEqual(hits, index.search(renamed))
        self.assertEqual([r["group"] for r in hits], ["other"])
        self.assertTrue(hits[0]["outside_mutation_menu"])

    def test_uncertain_menu_entry_retains_verified_pair_with_no_outside_credit(self):
        r = record("(some S0)", "q")
        old = verified(r)
        self.assertTrue(old["outside_mutation_menu"])
        self.assertNotIn("unresolved_menu", old)
        entry = verified(r, unresolved=["some S0"])
        self.assertFalse(entry["outside_mutation_menu"])
        self.assertEqual(entry["unresolved_menu"], ["some S0"])
        validate_entry(entry)

    def test_refuses_mutation_of_verified_content_and_heldout_promotion(self):
        r = record("(some S0)", "q")
        e = verified(r)
        altered = deepcopy(e)
        altered["candidate"] = "none"
        with self.assertRaises(ValueError):
            validate_entry(altered)
        with TemporaryDirectory() as folder:
            out = Path(folder, "bank.jsonl")
            with self.assertRaises(ValueError):
                write_bank(out, [e], train_inputs={r["input_key"]:r}, embargoed_keys=[r["input_key"]])
            with self.assertRaises(ValueError):
                write_bank(out, [e], train_inputs={r["input_key"]:dict(r, split="test")})
            write_bank(out, [e], train_inputs={r["input_key"]:r})
            self.assertEqual(RewriteIndex.load(out).search(r), [])
            alternate = deepcopy(e)
            alternate["verification"] = dict(reversed(alternate["verification"].items()))
            again = Path(folder, "again.jsonl")
            write_bank(again, [alternate], train_inputs={r["input_key"]:r})
            self.assertEqual(out.read_bytes(), again.read_bytes())


if __name__ == "__main__":
    unittest.main()
