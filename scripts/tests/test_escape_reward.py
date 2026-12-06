"""Check the CanDis gate and its interaction with symmetric group credit."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.symmetric_rlvr import share_group_credit, rloo


def make_draw(name, key, *, accepted, eligible, canonical, rules, novelty=0., repeat=0., typed=True):
    return dict(candidate=name, verification=dict(typed=typed, canonical_equal=canonical, command_rules=rules,
                                                  correctness_reward=float(accepted)), training_reward=dict(
        strict_accepted=accepted, novelty_eligible=eligible, normalized_candidate_sha256=key, prior_occurrences=0,
        novelty_decision="first_normalized_nonteacher" if novelty else "normalized_repeat" if eligible else "excluded",
        syntax_reward=.1 if typed else 0., repeat_reward=repeat, untyped_reward=0. if typed else -1.,
        novelty_reward=novelty, correctness_reward=float(accepted)))


class EscapeCredit(unittest.TestCase):
    def test_candis_and_normalized_novelty_remain_independent(self):
        rows = []
        for exclusion in ("normalized_input", "normalized_teacher"):
            draw = make_draw(exclusion, exclusion, accepted=True, eligible=True, canonical=False, rules=[])
            draw["training_reward"]["novelty_decision"] = exclusion
            rows.append(draw)
        rows.append(make_draw("no command decision", "U", accepted=True, eligible=False, canonical=False, rules=None))
        result = share_group_credit(rows, "candis-escape")
        self.assertEqual([draw["reward"] for draw in result], [1.1, 1.1, .1])
        self.assertEqual([draw["training_reward"]["novelty_reward"] for draw in result], [0., 0., 0.])

    def test_gate_keeps_all_other_credit_and_is_permutation_symmetric(self):
        raw = [
            make_draw("known", "K", accepted=True, eligible=False, canonical=True, rules=[]),
            make_draw("rule", "R", accepted=True, eligible=False, canonical=False, rules=["command rule"]),
            make_draw("unknown", "U", accepted=True, eligible=False, canonical=None, rules=None),
            make_draw("fresh", "E", accepted=True, eligible=True, canonical=False, rules=[], novelty=2.),
            make_draw("alias", "E", accepted=True, eligible=True, canonical=False, rules=[], repeat=-1.),
            make_draw("wrong", "W", accepted=False, eligible=False, canonical=False, rules=[]),
            make_draw("bad", None, accepted=False, eligible=False, canonical=None, rules=None, typed=False),
        ]
        ordinary = share_group_credit(copy.deepcopy(raw), "all-verified")
        gated = share_group_credit(copy.deepcopy(raw), "candis-escape")
        order = [5,0,2,1,3,6,4]
        permuted = share_group_credit([copy.deepcopy(raw[i]) for i in order], "candis-escape")
        self.assertEqual(permuted, [gated[i] for i in order])
        self.assertEqual([s["training_reward"]["correctness_reward"] for s in gated], [0.,0.,0.,1.,1.,0.,0.])
        self.assertEqual([s["training_reward"]["correctness_gate"] for s in gated],
                         ["recognized_by_candis"]*2 + ["unknown_membership"] + ["outside_candis"]*2 + ["unverified"]*2)
        a = rloo([s["reward"] for s in gated])
        self.assertEqual(rloo([s["reward"] for s in permuted]), [a[i] for i in order])
        for baseline, changed in zip(ordinary,gated,strict=True):
            before, after = baseline["training_reward"], changed["training_reward"]
            self.assertEqual(baseline["verification"], changed["verification"])
            for k in ("syntax_reward","novelty_reward","repeat_reward","untyped_reward","novelty_decision"):
                self.assertEqual(before[k],after[k])
        self.assertEqual(gated[-1]["reward"],-1.)
        self.assertEqual(gated[0]["reward"],.1)


if __name__ == "__main__":
    unittest.main()
