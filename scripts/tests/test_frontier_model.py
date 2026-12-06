"""Regression tests for prior-only feedback in the two paired live neural arms."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_model import FrontierPolicy


class TestPrompts(unittest.TestCase):
    def setUp(self):
        class Tokenizer:
            eos_token_id = 0

            def __init__(self):
                self.vocabulary = {}

            def apply_chat_template(self, messages, **settings):
                words = " ".join(m["content"] for m in messages).split()
                return [self.vocabulary.setdefault(word, len(self.vocabulary) + 1) for word in words]

            def encode(self, text, add_special_tokens=False):
                return [self.vocabulary.setdefault(word, len(self.vocabulary) + 1) for word in text.split()]

            def decode(self, ids):
                by_id = {token: word for word, token in self.vocabulary.items()}
                return " ".join(by_id[token] for token in ids)

        self.row = dict(input_key="q", group="heldout", id="query", context="sig S {}", source="some S")
        self.example = dict(input_key="b", group="train", example_id="demo", context="sig A {}",
                            source="some A", candidate="not no A")
        self.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0))
        self.tokenizer = Tokenizer()
        self.index = SimpleNamespace(search=lambda row: [self.example])
        self.closed = FrontierPolicy(self.model, self.tokenizer, self.index, True)
        self.open = FrontierPolicy(self.model, self.tokenizer, self.index, False)
        self.parent = dict(key="alternative", candidate="not no S", slot=3, depth=1)

    def test_same_prompt_until_feedback(self):
        self.assertEqual(self.closed.prompt(self.row, [], {}, 1), self.open.prompt(self.row, [], {}, 1))
        base = self.open.prompt(self.row, [self.parent], self.parent, 9)
        changed = self.closed.prompt(self.row, [self.parent], self.parent, 9)
        self.assertEqual(base[1:3], changed[1:3])
        self.assertIsNone(base[3])
        self.assertEqual(changed[3], self.parent)
        self.assertNotIn("not no S", self.tokenizer.decode(base[0]))
        self.assertIn("not no S", self.tokenizer.decode(changed[0]))
        self.assertIn("Predicate some S", self.tokenizer.decode(changed[0]))

    def test_overflow_retains_demonstrations_and_tries_earlier_answer(self):
        long = dict(key="large", candidate="some S and " * 100, slot=4, depth=2)
        original = self.open.prompt(self.row, [], {}, 1)
        self.assertEqual(original, self.closed.prompt(self.row, [long], long, 9))
        replacement = self.closed.prompt(self.row, [self.parent, long], long, 9)
        self.assertEqual(replacement[1:3], original[1:3])
        self.assertEqual(replacement[3], self.parent)

    def test_all_known_spellings_of_a_discovery_are_masked(self):
        found = dict(key="normalized", candidate="not no S", slot=2, depth=1)
        key = self.row["input_key"]
        self.closed.observe(dict(input_key=key, ordinal=2, normalized_candidate="normalized", stage="pivot",
                                 candidate=found["candidate"]))
        later = "(not no S)"
        sampled = (402, 400, 401)
        self.closed.observe(dict(input_key=key, ordinal=5, normalized_candidate="normalized", stage="model", candidate=later,
                                 generation=dict(token_ids=[*sampled, 0], stopped=True)))
        _, proof = self.closed.exclusion(key, [found], with_receipt=True)
        self.assertEqual(proof["blocked_token_sequences"], 3)
        self.assertEqual(proof["masked_keys"], 1)
        self.assertEqual(proof["mask_sources"], [["normalized", 2, []], ["normalized", 5, [5]]])
        for tokens in (self.tokenizer.encode(found["candidate"]), self.tokenizer.encode(later), sampled):
            self.assertTrue(self.closed.exclusion(key, [found]).contains(tokens))
            self.assertFalse(self.closed.exclusion(key, []).contains(tokens))
        self.assertFalse(self.closed.exclusion("another-input", [found]).contains(sampled))

    def test_future_pivots_and_same_group_demo_rejected(self):
        with self.assertRaises(ValueError):
            self.closed.prompt(self.row, [self.parent], self.parent, 3)
        contaminated = SimpleNamespace(search=lambda _: [{**self.example, "group": self.row["group"]}])
        policy = FrontierPolicy(self.model, self.tokenizer, contaminated, False)
        with self.assertRaises(ValueError):
            policy.prompt(self.row, [], {}, 1)


if __name__ == "__main__":
    unittest.main()
