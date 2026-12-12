from unittest import TestCase
from v37_robustness import boolean_only, contains


class Sensitivity(TestCase):
    def test_redundant_iff(self):
        p = ["IN", ["a"], ["b"]]
        q = ["SOME", ["S0"]]
        r = ["IFF", q, ["IFF", p, q]]
        self.assertTrue(boolean_only(p, r))
        self.assertTrue(contains(r, p))
        self.assertFalse(boolean_only(p, ["IFF", p, q]))

    def test_opaque_atoms(self):
        a, b = ["a"], ["b"]
        self.assertFalse(boolean_only(["IN", a, b], ["EQUALS", ["PLUS", a, b], b]))
        self.assertTrue(boolean_only(["NOT_IN", a, b], ["NOT", ["IN", a, b]]))

    def test_binders(self):
        p, q = ["p"], ["q"]
        a = ["qt:ALL", ["x"], ["IMPLIES", p, q]]
        b = ["qt:ALL", ["x"], ["OR", q, ["NOT", p]]]
        self.assertTrue(boolean_only(a, b))
        b[0] = "qt:SOME"
        self.assertFalse(boolean_only(a, b))

    def test_limit(self):
        self.assertIsNone(boolean_only(["OR", *[[str(i)] for i in range(17)]], ["p"]))
