from types import SimpleNamespace
from unittest import TestCase

from v37_cpu import inventory


class CompleteMenuTests(TestCase):
    def test_selection_uses_the_entire_generator_and_rechecks_alias_spellings(self):
        menu = {
            "keys": {
                "seen": "a",
                "alias": "a",
                "new": "b",
                "input": "s",
                "teacher": "t",
                "bad": None,
            },
            "uniform32": ["seen", "input", "teacher"],
            "raw": ["bad", "seen", "alias", "input", "teacher", "new"],
        }
        screen = SimpleNamespace(
            residual=[{"input_key": "k", "id": "one", "origin": "synthetic"}],
            menus={"k": menu},
            references={"k": {"source": "s", "teachers": ["t"]}},
            prefix={
                "k": [
                    {"candidate": "seen", "normalized_candidate": "a"},
                    {"candidate": None, "normalized_candidate": None},
                ]
            },
        )
        options = {r["candidate"]: r for r in inventory(screen)[0]["options"]}
        self.assertEqual(
            {k: r["selection"] for k, r in options.items()},
            {
                "seen": "already_evaluated_spelling",
                "alias": "fresh_spelling_of_seen_key",
                "new": "fresh_key",
                "input": "input_key",
                "teacher": "teacher_key",
                "bad": "untyped",
            },
        )
        self.assertFalse(options["alias"]["in_uniform32"])
        self.assertTrue(options["alias"]["key_evaluated"])
        self.assertFalse(options["alias"]["spelling_evaluated"])
        self.assertFalse(options["new"]["key_evaluated"])
