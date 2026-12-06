"""Regression tests for binding, shared schema variables and declaration dependence."""

import unittest


from cluster import verify_pattern
from logic import Encoder, inline_lets, names_and_constraints


class TranslationTests(unittest.TestCase):
    def test_difference_exchange(self):
        enc = Encoder(names_and_constraints("sig S0 {} sig S1 {} sig S2 {}"))
        a, b, c = ([f"sig:this/S{i}"] for i in range(3))
        left, right = (
            ["IN", ["MINUS", a, sub], rest] for sub, rest in ((c, b), (b, c))
        )
        self.assertEqual(enc.query(enc.term(left) != enc.term(right))[0], "unsat")

    def test_relaxed_singletons(self):
        enc = Encoder(
            names_and_constraints("sig S0 {} one sig V0 in S0 {} one sig V1 in S0 {}")
        )
        v0, v1 = (["sig:this/" + i] for i in ("V0", "V1"))
        left, right = ["EQUALS", v0, v1], ["IN", v1, v0]
        diff = enc.term(left) != enc.term(right)
        self.assertEqual(enc.query(diff)[0], "sat")
        ax = enc.axioms()
        self.assertEqual(
            enc.query(diff, [ax["lone.V0"], ax["nonempty.V1"]])[0], "unsat"
        )

    def test_let_avoids_capture(self):
        decl = ["decl:1:false:false:false", ["ONEOF", ["sig:this/S0"]]]
        inner = ["qt:ALL", decl, ["IN", ["bound:2"], ["bound:1"]]]
        before = ["qt:SOME", decl, ["let", ["bound:1"], inner]]
        self.assertEqual(
            inline_lets(before),
            ["qt:SOME", decl, ["qt:ALL", decl, ["IN", ["bound:2"], ["bound:1"]]]],
        )
        # A shadowed outer variable used in a let *under* a new binder needs to shift twice.
        nested = [
            "qt:SOME",
            decl,
            [
                "let",
                ["bound:1"],
                ["qt:NO", decl, ["qt:ALL", decl, ["IN", ["bound:3"], ["bound:1"]]]],
            ],
        ]
        self.assertEqual(
            inline_lets(nested)[-1][-1][-1], ["IN", ["bound:3"], ["bound:1"]]
        )

    def test_quantified_holes_preserve_dependence(self):
        dom = ["R1", ["?h0"]]
        d = ["decl", ["decl:1:false:false:false", ["R1", ["ONEOF", dom]]]]
        body = ["B", ["?h1"]]
        left = ["B", ["qt:ALL", d, body]]
        right = ["B", ["qt:NO", d, ["B", ["NOT", body]]]]
        fixed = verify_pattern(left, right, 0, 100000, {"?h0": [], "?h1": [1]}, set())
        self.assertEqual(fixed["status"], "unconditionally_valid")
        right = ["B", ["qt:NO", d, ["B", ["NOT", ["B", ["?h2"]]]]]]
        separated = verify_pattern(
            left, right, 0, 100000, {"?h0": [], "?h1": [1], "?h2": [1]}, set()
        )
        self.assertEqual(separated["status"], "refuted_generalization")
        # all x.P(x) iff some x.P(x) fails even when the domain is declared nonempty
        right = ["B", ["qt:SOME", d, body]]
        split = verify_pattern(
            left, right, 0, 100000, {"?h0": [], "?h1": [1]}, {("some", "?h0")}
        )
        self.assertEqual(split["status"], "refuted_generalization")


if __name__ == "__main__":
    unittest.main()
