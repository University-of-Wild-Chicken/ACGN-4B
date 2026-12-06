"""Regression tests for scope-free theorem matching inside Alloy binders."""

import unittest

from scripts.escape_families.lean_instances import matched_rules

A, B, C = ["sig:S0"], ["sig:S1"], ["sig:S2"]
V1, V2 = ["bound:1"], ["bound:2"]


def quantified(operator, domain, body, multiplicity="ONEOF"):
    return ["qt:" + operator, ["decl:1:false:false:false", [multiplicity, domain]], body]


def laws(a, b):
    return {name for name, _ in matched_rules(a, b)}


class LeanInstances(unittest.TestCase):
    def test_bound_operands_in_outer_context(self):
        source = quantified("ALL", C, ["EQUALS", V1, A])
        target = quantified(
            "ALL",
            C,
            ["AND", quantified("ALL", V1, ["IN", V1, A]), quantified("ALL", A, ["IN", V1, V2])],
        )
        self.assertIn("equalityAsInclusions", laws(source, target))
        captured = quantified(
            "ALL",
            C,
            ["AND", quantified("ALL", V1, ["IN", V1, A]), quantified("ALL", A, ["IN", V1, V1])],
        )
        self.assertNotIn("equalityAsInclusions", laws(source, captured))

    def test_singleton_range_and_surrounding_context(self):
        absorbed = ["OR", quantified("SOME", A, ["IN", V1, B]), ["SOME", A]]
        self.assertIn("existsAbsorbedByNonempty", laws(absorbed, ["SOME", A]))
        maybe_empty = ["OR", quantified("SOME", A, ["IN", V1, B], "SETOF"), ["SOME", A]]
        self.assertNotIn("existsAbsorbedByNonempty", laws(maybe_empty, ["SOME", A]))
        left = ["AND", ["SOME", B], absorbed]
        right = ["AND", ["SOME", C], ["SOME", A]]
        self.assertFalse(laws(left, right))

    def test_simultaneous_holes_in_difference_exchange(self):
        source = ["IN", ["MINUS", A, C], B]
        self.assertIn("differenceExchange", laws(source, ["IN", ["MINUS", A, B], C]))
        self.assertNotIn("differenceExchange", laws(source, ["IN", ["MINUS", B, A], C]))


if __name__ == "__main__":
    unittest.main()
