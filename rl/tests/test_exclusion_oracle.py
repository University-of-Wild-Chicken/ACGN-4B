from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl.equality_explorer.exclusion_oracle import ExclusionOracle, summarize
from rl.equality_explorer.score_exclusion import repair_tail, validate_generation


def digest(text):
    return sha256(text.encode()).hexdigest()


class ExclusionOracleTests(unittest.TestCase):
    def setUp(self):
        self.records = [dict(id=i, input_key=str(i), context="ctx") for i in (1, 2, 3)]
        self.references = {
            r["input_key"]: dict(source=digest("input"), source_ast=digest("source_ast"),
                                 teachers=[digest("teacher")]) for r in self.records}
        self.verifications = []
        self.transfers = []
        self.aliases = dict(pre="alias", fresh="alias", found_alias="alias", alt_teacher="teacher",
                            alt_input="input", provisional="provisional")

    def verify(self, record, text):
        self.verifications.append((record["id"], text))
        bounded = text not in ("?", "counterexample")
        typed = text != "?"
        verdict = dict(status="BOUNDED_EQUIVALENT" if bounded else ("COUNTEREXAMPLE" if typed else "UNTYPED"),
                       syntax_reward=.1 if typed else 0., reward=float(bounded) + (.1 if typed else 0.),
                       correctness_reward=float(bounded), typed=typed, accepted=bounded, positive_sat=True,
                       negative_sat=True, counterexample=not bounded, rewarder_score=float(bounded),
                       solver="sat4j", scope=3, bitwidth=3, maxseq=3, source_ast_sha256=digest("source_ast"),
                       candidate_ast_sha256=digest(text), canonical_equal=text == "pre",
                       source_canonical=digest("can"), candidate_canonical=digest("can" if text == "pre" else text),
                       command_rules=[])
        return verdict

    def norm(self, context, text):
        return dict(ast_sha256=digest(text), normalized_sha256=digest(self.aliases.get(text, text)),
                    unresolved_obligations=["obligation"] if text == "provisional" else [])

    def transfer(self, record, text):
        self.transfers.append((record["id"], text))
        return [dict(scope=k, bitwidth=4, solver="sat4j", status="BOUNDED_EQUIVALENT",
                     positive_sat=True, negative_sat=True, counterexample=False) for k in (4, 5)]

    def oracle(self):
        return ExclusionOracle(self.records, self.references, self.verify, self.norm, self.transfer)

    def draw(self, oracle, idx, ordinal, candidate):
        return oracle.score(dict(id=idx, input_key=str(idx), ordinal=ordinal, candidate=candidate, seed=87))

    def test_exclude_only_after_full_verification_and_keep_first_evidence(self):
        oracle = self.oracle()
        results = [self.draw(oracle, 1, i, text) for i,text in enumerate(
            ("?", "?", "alt_teacher", "alt_teacher", "alt_input", "counterexample", "pre", "fresh",
             "found_alias", "pre", "fresh", "provisional", "provisional"), 1)]
        self.assertEqual([r["reason"] for r in results], [
            "untyped", "untyped", "teacher", "teacher", "input", "scope3_rejected", "candis", "discovery",
            "excluded_normalized", "excluded_surface", "excluded_surface", "undetermined_membership",
            "undetermined_membership"])
        self.assertEqual([r["ordinal"] for r in results if r["exclude_body"]], [8, 9, 10, 11])
        self.assertEqual([r["evidence_ordinal"] for r in results if r["evidence_ordinal"] is not None],
                         [1, 3, 7, 8, 12])
        self.assertEqual([r["ordinal"] for r in results if r["discovery"]], [8])
        self.assertFalse(results[7]["first_output"])  # earlier spelling was recognized by CanDis
        self.assertEqual(self.transfers, [(1, "fresh"), (1, "provisional")])
        self.assertEqual(len(self.verifications), 8)
        self.assertEqual(results[7]["candidate_sha256"], digest("fresh"))
        self.assertTrue(self.draw(oracle, 2, 1, "fresh")["discovery"])

    def test_scope_five_refutation_does_not_exclude_normalized_key(self):
        self.aliases.update(weak="same", robust="same")
        oracle = self.oracle()

        def checked_transfer(record, text):
            checks = self.transfer(record, text)
            if text == "weak":
                checks[1].update(status="COUNTEREXAMPLE", counterexample=True)
            return checks

        oracle.transfer = checked_transfer
        weak = self.draw(oracle, 1, 1, "weak")
        self.assertEqual(weak["reason"], "larger_scope_rejected")
        self.assertFalse(weak["exclude_body"])
        self.assertEqual(self.draw(oracle, 1, 2, "weak")["evidence_ordinal"], 1)
        robust = self.draw(oracle, 1, 3, "robust")
        self.assertTrue(robust["discovery"])
        self.assertFalse(robust["first_output"])
        self.assertEqual(self.draw(oracle, 1, 4, "weak")["reason"], "excluded_surface")

    def test_unknown_candis_never_blocks_even_when_every_scope_passes(self):
        oracle = self.oracle()

        def unknown(record, text):
            verdict = self.verify(record, text)
            verdict.update(canonical_equal=None, canonical_status="CANONICAL_ERROR")
            verdict.pop("command_rules")
            return verdict

        oracle.verify = unknown
        first = self.draw(oracle, 1, 1, "unknown")
        repeated = self.draw(oracle, 1, 2, "unknown")
        self.assertTrue(first["possible_discovery"] and repeated["possible_discovery"])
        self.assertFalse(first["exclude_body"] or repeated["exclude_body"])
        self.assertFalse(first["discovery"] or repeated["discovery"])
        self.assertEqual(repeated["evidence_ordinal"], 1)
        summary = summarize(self.records, [first, repeated], budget=2)
        self.assertEqual(summary["possible_additional_pairs"], 1)
        self.assertEqual(summary["hit_at"]["2"]["maximum_hits"], 1)
        self.assertEqual(summary["hit_at"]["2"]["hits"], 0)

    def test_resume_cache_hit_rates_and_unknown_upper_bounds(self):
        oracle = self.oracle()
        out = [self.draw(oracle, 1, 1, "provisional"), self.draw(oracle, 2, 1, "?"),
               self.draw(oracle, 1, 2, "fresh"), self.draw(oracle, 2, 2, "provisional")]
        replay = self.oracle()
        for draw in out:
            replay.histories[draw["input_key"]].observe(draw)
        self.assertEqual(self.draw(replay, 1, 3, "fresh"), self.draw(oracle, 1, 3, "fresh"))
        result = summarize(self.records, out, budget=4)
        self.assertEqual(list(result["hit_at"]), ["1", "4"])
        self.assertEqual(result["hit_at"]["1"]["hits"], 0)
        self.assertEqual(result["hit_at"]["1"]["maximum_hits"], 1)
        self.assertEqual(result["hit_at"]["4"]["hits"], 1)
        self.assertEqual(result["hit_at"]["4"]["maximum_hits"], 2)
        self.assertEqual(result["hit_at"]["4"]["rate"], 1 / 3)
        self.assertEqual(result["draws_per_input_histogram"], {0: 1, 2: 2})

    def test_reject_nonempty_initial_history(self):
        with self.assertRaisesRegex(ValueError, "zero finds"):
            ExclusionOracle(self.records, self.references, self.verify, self.norm, self.transfer,
                            history=[dict(id=1, input_key="1", candidates=["old"])])

    def test_raw_generation_report_binding(self):
        kwargs = dict(inputs=4, arm="test", seed=93, budget=8, history_sha256="h", schedule_sha256="s")
        uniform = dict(complete=True, arm="test", draws=29, inputs=4, settings=kwargs, draws_sha256="ledger")
        neural = dict(complete=True, draws=29, inputs=4, seed=93, raw_budget=8, schedule_sha256="s",
                      history_sha256="h", ledger_sha256="ledger")
        for report in (uniform, neural):
            validate_generation(report, kwargs, 29, "ledger")
            for marker in ("history_sha256", "schedule_sha256", "seed"):
                r = deepcopy(report)
                r.get("settings", r)[marker] = None
                with self.assertRaises(ValueError):
                    validate_generation(r, kwargs, 29, "ledger")
            with self.assertRaises(ValueError):
                validate_generation(report, kwargs, 30, "ledger")
            with self.assertRaises(ValueError):
                validate_generation(report, kwargs, 29, "changed-ledger")

    def test_repair_only_uncommitted_partial_line(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, "draws.jsonl")
            path.write_bytes(b'{"ordinal":1}\n' + b'x' * 100000)
            repair_tail(path)
            self.assertEqual(path.read_bytes(), b'{"ordinal":1}\n')
            repair_tail(path)
            self.assertEqual(path.read_bytes(), b'{"ordinal":1}\n')


if __name__ == "__main__":
    unittest.main()
