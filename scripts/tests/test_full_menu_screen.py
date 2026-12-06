"""Register the 406-input supplement, including negative spelling aliases and their exact ordinals."""

from collections import Counter
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier_feedback_audit import sealed_schedule
from full_menu_screen import continue_screen
from replicate import ROOT
from residual_search import handoff, load_screen, schedule_slots
from rl.equality_explorer.exclusion_oracle import ExclusionOracle


class FullMenuScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capped = load_screen(ROOT / "evidence/v3.6/escape-residual/cpu-screen", sealed_schedule())
        cls.screen = continue_screen(capped, ROOT / "evidence/v3.6/escape-full-root")

    def test_allocation_and_historical_prefix(self):
        self.assertEqual(Counter(self.screen.budgets.values()), {12: 86, 13: 320})
        self.assertEqual(self.screen.full_root["cost"]["checked_spellings"], 274)
        self.assertEqual(self.screen.full_root["protocol"]["supplemental_cache_entries"], 181)
        self.assertEqual(len(self.screen.residual), 406)
        extended = schedule_slots(12, 13, paired_rounds=5)
        self.assertEqual(schedule_slots(11, 12), extended[:48])
        self.assertEqual(extended[48:], [13, None, None, None])

    def test_all_supplemental_verdicts_are_exact_cache_hits(self):
        def unexpected(*args):
            self.fail("Attempted to repeat native operations while restoring or replaying a CPU verdict")

        checked, aliases = 0, 0
        for row in self.screen.residual:
            key = row["input_key"]
            oracle = ExclusionOracle(
                [row], {key: self.screen.references[key]}, unexpected, unexpected, unexpected
            )
            state = SimpleNamespace(
                key=key,
                oracle=oracle,
                seen=set(),
                source={},
                unbuilt=[{}],
                pool={},
                frozen_menu=self.screen.menus[key],
            )
            prefix = self.screen.prefix[key]
            handoff(state, prefix, 52, SimpleNamespace(observe=lambda _: None))
            self.assertFalse(state.pool)
            h = oracle.histories[key]
            known = {d["normalized_candidate"] for d in prefix[:32] if d["candidate"] is not None}
            for d in prefix[32:]:
                checked += 1
                aliases += d["normalized_candidate"] in known
                known.add(d["normalized_candidate"])
                repeat = oracle.score(
                    dict(
                        id=row["id"],
                        input_key=key,
                        ordinal=h.next_ordinal,
                        seed=0,
                        candidate=d["candidate"],
                    )
                )
                self.assertEqual(repeat["evidence_ordinal"], d["ordinal"])
                self.assertEqual(repeat["reason"], d["reason"])
                self.assertEqual(repeat["first_output"], False)
        self.assertEqual((checked, aliases), (181, 3))


if __name__ == "__main__":
    unittest.main()
