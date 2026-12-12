"""The pinned fallback only handles the one known combination of failures."""

import ast
from copy import deepcopy
from unittest import TestCase

from audit_pivot32 import read
from v37_higher_order_recovery import EXPECTED, OUT, matches


class Recovery(TestCase):
    def setUp(self):
        self.row = {"id": EXPECTED[0]}
        self.raw = ast.literal_eval(
            read(OUT / "incident.json")["error"].split(EXPECTED[0] + ": ", 1)[1]
        )

    def test_pinned_failure(self):
        self.assertTrue(matches(self.row, self.raw))

    def test_never_changes_a_solver_decision_or_timeout(self):
        for key, value in dict(
            correctness_reward=1,
            accepted=True,
            typed=False,
            solver="sat4j",
            counterexample=False,
            recovery="strict-double-timeout-concrete-mismatch",
            status="TIMEOUT",
            canonical_equal=True,
        ).items():
            with self.subTest(key=key):
                self.assertFalse(matches(self.row, {**self.raw, key: value}))

    def test_never_changes_unrelated_fallback(self):
        self.assertFalse(matches({"id": "another"}, self.raw))
        self.assertFalse(matches(self.row, dict(self.raw, detail="unknown exception")))
        for key in ["source_ast_sha256", "candidate_ast_sha256"]:
            changed = deepcopy(self.raw)
            changed[key] = changed["pinned_candis_error"][key] = "0" * 64
            self.assertFalse(matches(self.row, changed))
