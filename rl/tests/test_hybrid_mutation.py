from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from rl.equality_explorer.hybrid_mutation import evaluate_input, keyed_menu
from rl.equality_explorer.compare_hybrid import arm_metrics
from rl.equality_explorer.mutation_membership import normalize_menu, root_support


class FakeOracle:
    """Accept named fixture classes, using the original input's identity."""
    def __init__(self, records, refs, verify, normalize, transfer, budget):
        self.histories = {r["input_key"]: SimpleNamespace(found=set()) for r in records}

    def score(self, draw):
        text = draw["candidate"]
        key = text.split("_")[0]
        found = self.histories[draw["input_key"]].found
        discover = key in ("rootfind", "pivot", "child") and key not in found
        if discover:
            found.add(key)
        return dict(**draw, typed=True, normalized_candidate=key, exclude_body=key in found, discovery=discover)


class HybridMutationTests(TestCase):
    def test_type_invalid_edit_keeps_its_mutation_slot(self):
        normalizer = Mock()
        normalizer.normalize.side_effect = RuntimeError("Type error: expected a formula")
        verifier = Mock()
        record = {"context": "sig A {}", "source": "some A"}
        with patch("rl.equality_explorer.hybrid_mutation.mutation_menu", return_value=["not A"]):
            rejected = {"typed": False, "status": "TYPE_ERROR", "accepted": False,
                        "detail": "Type error: expected a formula"}
            verifier.score.return_value = rejected
            self.assertEqual(keyed_menu(record, "some A", normalizer, verifier),
                             (["not A"], {"not A": None}))
            for typed, status in [(True, "TYPE_ERROR"), (False, "TIMEOUT")]:
                with self.subTest(typed=typed, status=status), self.assertRaises(RuntimeError):
                    verifier.score.return_value = {**rejected, "typed": typed, "status": status}
                    keyed_menu(record, "some A", normalizer, verifier)
            normalizer.normalize.side_effect = RuntimeError("worker unavailable")
            verifier.score.return_value = rejected
            with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
                keyed_menu(record, "some A", normalizer, verifier)

    def replay(self, *, has_pivot=True, empty=False, unresolved=()):
        root = {} if empty else {"rootfind": "rootfind", "rootfind_alias": "rootfind", "failed": "failed"}
        initial = [] if empty else [dict(ordinal=i+1, seed=3, candidate=t)
                                   for i,t in enumerate(["rootfind"]+["failed"]*7)]
        texts = ["pivot", "rootfind_alias"]+["failed"]*6 if has_pivot else ["failed"]*8
        middle = [dict(ordinal=i+1, seed=8, candidate=t) for i,t in enumerate(texts)]
        record = dict(input_key="input",id="i",source="original",context="")
        with patch("rl.equality_explorer.hybrid_mutation.ExclusionOracle",FakeOracle), \
             patch("rl.equality_explorer.hybrid_mutation.keyed_menu", return_value=(["child"],{"child":"child"})):
            return evaluate_input(record,{"source":"source"},{"uniform32":list(root),"keys":root,"unresolved_menu":unresolved},
                                  initial,middle,Mock(),Mock(),None,Mock(),7493)["arms"]

    def test_unresolved_root_preserves_discovery_but_blocks_pivots_and_outside_credit(self):
        e = self.replay(unresolved=["failed"])
        self.assertEqual(e["hybrid"]["pivots"], [])
        draws = e["hybrid"]["draws"]
        self.assertTrue(draws[8]["discovery"])
        self.assertFalse(any(d["outside_root_menu"] for d in draws))
        self.assertEqual([d["stage"] for d in draws[16:]], ["local_root"] * 16)
        result, _, _ = arm_metrics({"input": draws}, {"input": None})
        self.assertGreater(result["distinct"], 0)
        self.assertEqual(result["verified_ood"], 0)

    def test_untyped_option_and_unresolved_typed_option_have_distinct_effects(self):
        def normalize(_, term):
            if term == "bad":
                raise RuntimeError("Cannot normalize resolved formula 'bad': unknown name")
            return {"normalized_sha256":"k", "unresolved_obligations":["o"] if term=="unsure" else []}
        verdict = lambda _: {"status":"TYPE_ERROR", "typed":False, "accepted":False}
        options = ["bad", "ok", "unsure"]
        keys, unresolved = normalize_menu(options, "", normalize, verdict)
        self.assertEqual(keys, {"bad":None, "ok":"k", "unsure":"k"})
        self.assertEqual(unresolved, ["unsure"])
        self.assertIsNone(root_support(dict(uniform32=options, keys=keys, unresolved_menu=unresolved)))
        keys, unresolved = normalize_menu(options[:2], "", normalize, verdict)
        self.assertEqual(root_support(dict(uniform32=options[:2], keys=keys, unresolved_menu=unresolved)), {None,"k"})

    def test_replayed_alias_consumes_slot_then_old_pivot_drives_only_eligible_child(self):
        e=self.replay()
        pivot=e["hybrid"]["draws"]
        self.assertTrue(pivot[9]["blocked_replay"])
        self.assertEqual((pivot[9]["ordinal"],pivot[9]["allocated_slot"]),(10,10))
        self.assertEqual((pivot[16]["candidate"],pivot[16]["parent_slot"],pivot[16]["stage"]),("child",9,"local_pivot"))
        self.assertEqual([d["stage"] for d in pivot[17:]],["local_root"]*15)
        control=e["always_root"]["draws"]
        self.assertEqual([d["candidate"] for d in pivot[17:]],[d["candidate"] for d in control[17:]])
        self.assertEqual([d["seed"] for d in pivot[17:]],[d["seed"] for d in control[17:]])

    def test_zero_menu_keeps_allocated_gaps_and_contiguous_model_draws(self):
        e=self.replay(has_pivot=False,empty=True)
        for arm in e.values():
            self.assertEqual([x["ordinal"] for x in arm["draws"]],list(range(1,9)))
            self.assertEqual([x["allocated_slot"] for x in arm["draws"]],list(range(9,17)))
            self.assertEqual(len(arm["unused"]),24)
