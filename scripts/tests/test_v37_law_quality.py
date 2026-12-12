"""Regression cases over resolved trees. Run in the z3-solver audit environment."""

from unittest import TestCase

from v37_law_quality import certify, declarations

A, B, C, V = [[f"sig:this/{k}"] for k in ("S0", "S1", "S2", "V0")]
F = ["field:this/S0/F0"]
X = ["bound:1"]
CONTEXT = "sig S0 { F0: set S0 } sig S1, S2 in S0 {} one sig V0 in S0 {}"
P = ["IN", V, B]


def binding(op, domain, body):
    return ["qt:" + op, ["decl:1:false:false:false", ["ONEOF", domain]], body]


class LawQualityTests(TestCase):
    def test_neutral_splices_and_implicit_membership(self):
        for candidate in (
            ["IFF", P, ["LONE", V]],
            ["AND", P, ["SOME", A]],
            ["IMPLIES", ["SOME", A], P],
            ["IN", V, ["ONEOF", B]],
            ["IFF", ["NOT", P], ["NO", A]],
        ):
            with self.subTest(candidate=candidate):
                result = certify(CONTEXT, P, candidate)
                self.assertTrue(result["proved"])
                self.assertFalse(result["nontrivial"])
                self.assertIn("declaration_tautology_splice", result["flags"])

    def test_invalid_and_unresolved_are_not_laws(self):
        self.assertFalse(certify(CONTEXT, P, ["IN", V, C])["proved"])
        self.assertFalse(certify(CONTEXT, P, P, limit=1)["nontrivial"])
        self.assertFalse(certify(CONTEXT + " fact { some S1 }", P, P)["proved"])

    def test_clean_guard_minimization(self):
        src = ["IN", ["MINUS", A, C], B]
        dst = ["EQUALS", ["PLUS", B, C], A]
        result = certify(CONTEXT, src, dst)
        self.assertEqual(result["sufficient_constraints"], ["subset.S1", "subset.S2"])
        self.assertTrue(result["nontrivial"] and result["minimality_verified"])
        self.assertFalse(result["unconditional"])
        relaxed = "sig S0 {} sig S1, S2 in S0 {}"
        inverse = ["IN", ["MINUS", A, B], C]
        self.assertTrue(certify(relaxed, src, inverse)["unconditional"])

    def test_nested_guard_and_shadowed_slots(self):
        for src, dst in [
            (P, binding("SOME", V, ["IN", X, B])),
            (["NO", B], binding("ALL", A, binding("NO", A, ["IN", X, B]))),
        ]:
            v = certify(CONTEXT, src, dst)
            self.assertTrue(v["proved"])
            self.assertIn("vacuous_or_singleton_binder", v["flags"])
        src = binding("ALL", A, ["IN", X, B])
        dst = binding("ALL", A, ["IFF", ["IN", X, B], ["SOME", A]])
        self.assertIn(
            "vacuous_guard", certify("sig S0 {} sig S1 in S0 {}", src, dst)["flags"]
        )

    def test_later_domain_counts_as_use(self):
        src = ["NO", ["INTERSECT", ["JOIN", A, F], B]]
        dst = [
            "qt:ALL",
            ["decl:1:false:false:false", ["ONEOF", A]],
            ["decl:1:false:false:false", ["ONEOF", ["JOIN", X, F]]],
            ["NOT_IN", X, B],
        ]
        v = certify(CONTEXT, src, dst)
        self.assertTrue(v["unconditional"] and v["nontrivial"])

    def test_closure_columns_but_not_identity(self):
        for op, expected in [("CLOSURE", True), ("RCLOSURE", False)]:
            src = ["IN", ["JOIN", ["sig:univ"], [op, F]], A]
            self.assertEqual(certify(CONTEXT, src, ["TRUE"])["proved"], expected)

    def test_training_grouped_declarations(self):
        d = declarations(
            "abstract sig S0 {F0: some S0, F1: S1 -> S2} "
            "one sig S1, S2 extends S0 {}"
        )
        self.assertEqual(d["singleton"], ["S1", "S2"])
        self.assertEqual(d["fields"]["F1"], ["S0", "S1", "S2"])
