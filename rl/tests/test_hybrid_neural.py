import unittest
from rl.equality_explorer.hybrid_neural import aligned_teacher, make_prompt, score_reward


class HybridPolicyTests(unittest.TestCase):
    def test_strict_find_and_normalized_full_menu_control_extra_credit(self):
        base = dict(syntax_reward=.1, correctness_reward=1., untyped_reward=0.,
                    repeat_reward=-.75, prior_occurrences=1, repeat_scale=.75)
        refs = dict(menu={"mutant spelling":"inside"},unresolved_menu=[])
        for key,discovered,expected in (("inside",True,0.), ("outside",True,2.),
                                        ("outside",False,0.), (None,False,0.)):
            out = score_reward(base, dict(normalized_candidate=key,discovery=discovered),refs)
            self.assertEqual(out["outside_menu_reward"],expected)
            self.assertAlmostEqual(out["reward"],.35 + (2. if discovered else 0.) + expected)
        refs["unresolved_menu"]=["candidate"]
        self.assertEqual(score_reward(base,dict(normalized_candidate="outside",discovery=True),refs)["outside_menu_reward"],0.)

    def test_teacher_names_are_aligned_and_fresh_binders_avoid_capture(self):
        other = dict(context="sig S7 {}", source="some S7", target="all V0: S7 | V0 in S7")
        query = dict(context="sig S3 {}",source="some S3")
        self.assertEqual(aligned_teacher(other,query),"all V0 : S3 | V0 in S3")

    def test_rag_prompt_logs_the_examples_it_actually_used(self):
        class Tokens:
            def apply_chat_template(self, messages, **kwargs):
                self.user = messages[-1]["content"]
                return [0] * (10 + 30 * self.user.count("Verified rewrite"))
        row=dict(id="q",input_key="query",group="heldout",context="sig S0 {}",source="some S0")
        ex=dict(input_key="other",group="train",context="sig S3 {}", source="some S3",candidate="not no S3")
        retrieved=dict(id="q",input_key="query",examples=[dict(ex,example_id="a"),dict(ex,example_id="b")])
        tokenizer=Tokens()
        _, used=make_prompt(tokenizer,row,retrieved,max_length=55,horizon=10)
        self.assertEqual(used,["a"])
        self.assertIn("not no S3",tokenizer.user)
        self.assertTrue(tokenizer.user.endswith("some S0"))
        retrieved["examples"][0]["group"]="heldout"
        with self.assertRaises(ValueError):
            make_prompt(tokenizer,row,retrieved,max_length=55,horizon=10)
