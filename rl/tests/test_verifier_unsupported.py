import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rl.equality_explorer.verifier import SKOLEMIZATION_ERROR, Verifier


class UnsupportedSkolemizationTests(unittest.TestCase):
    def setUp(self):
        self.verdict = dict(id=1, status="SOLVER_ERROR", detail=SKOLEMIZATION_ERROR, typed=True,
                            syntax_reward=0.1, accepted=False, correctness_reward=0, reward=0.1,
                            rewarder_score=None, source_ast_sha256="1"*64, candidate_ast_sha256="2"*64)

    def score(self, verdict, typed_event=True):
        messages = ([dict(id=1, event="typed")] if typed_event else []) + [verdict]
        output = "\n".join(json.dumps(item) for item in messages).encode() + b"\n"
        verifier = Verifier.__new__(Verifier)
        verifier.sequence = 0
        verifier.timeout = 20
        verifier.process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(output))
        with patch("rl.equality_explorer.verifier.select.select", return_value=([verifier.process.stdout], [], [])):
            return verifier.score("sig S0 {}", "some S0", "all V0: set S0 | some V0")

    def test_native_translator_diagnostic_changes_only_the_status(self):
        expected = {**self.verdict, "status": "HIGHER_ORDER_UNSUPPORTED"}
        self.assertEqual(self.score(self.verdict), expected)

    def test_other_errors_and_inconsistent_protocol_fields_pass_through(self):
        for changed in (dict(status="WORKER_ERROR"), dict(status="CANONICAL_ERROR"),
                        dict(detail="ErrorFatal: Out of memory"),
                        dict(detail=SKOLEMIZATION_ERROR + " additional diagnostic"),
                        dict(typed=False), dict(accepted=True), dict(correctness_reward=1),
                        dict(reward=0), dict(syntax_reward=0), dict(rewarder_score=1),
                        dict(counterexample=False), dict(solver="sat4j"), dict(positive_sat=False),
                        dict(negative_sat=True)):
            with self.subTest(changed=changed):
                verdict = {**self.verdict, **changed}
                self.assertEqual(self.score(verdict), verdict)
        self.assertEqual(self.score(self.verdict, typed_event=False), self.verdict)


if __name__ == "__main__":
    unittest.main()
