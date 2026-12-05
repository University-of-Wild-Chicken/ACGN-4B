import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from rl.equality_explorer.exclusion_mutation import SearchPool, generate
from rl.equality_explorer.train import stable_seed


class MutationExclusionTests(unittest.TestCase):
    def test_failed_attempts_remain_and_confirmed_class_removes_every_alias(self):
        keys = {"A": "p", "parenthesized A": "p", "B": "q", "invalid": None}
        pool = SearchPool(list(keys), keys, 7493)
        for text, dst in keys.items():
            pool.acknowledge(text, dict(candidate=text, discovery=False, normalized_candidate=dst))
        self.assertEqual(pool.available, list(keys))
        pool.acknowledge("A", dict(candidate="A", normalized_candidate="p", discovery=True, typed=True))
        self.assertEqual(pool.available, ["B", "invalid"])
        with self.assertRaises(ValueError):
            pool.acknowledge("parenthesized A", dict(candidate="parenthesized A", normalized_candidate="p"))

    def test_resume_redraws_failed_body_and_exhausts_only_verified_or_empty_menu(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "generated"
            out.mkdir()
            def save(path, data):
                path.write_text("".join(json.dumps(row) + "\n" for row in data))
            inputs = [dict(id=k, input_key=k) for k in ("never", "found", "empty")]
            save(root / "schedule", inputs)
            save(root / "history", [dict(**r, normalized_keys=[]) for r in inputs])
            menus = [{"A": "p"}, {"B": "q", "( B )": "q"}, {}]
            save(root / "menus", [dict(**r, keys=m, uniform32=list(m)) for r, m in zip(inputs, menus)])
            seed = lambda k: stable_seed(7493, "exclusion-mutation", k)
            chosen = random.Random(seed("found")).choice(list(menus[1]))
            replies = []
            for ordinal in range(1, 4):
                replies.append(dict(**inputs[0], seed=seed("never"), ordinal=ordinal, candidate="A",
                                    discovery=False, normalized_candidate="p", typed=True))
                if ordinal == 1:
                    replies.append(dict(**inputs[1], seed=seed("found"), ordinal=1, candidate=chosen,
                                        discovery=True, normalized_candidate="q", typed=True))
            save(root / "acks", replies)
            draw = dict(**inputs[0], seed=seed("never"), ordinal=1, candidate="A", remaining_menu=1)
            (out / "draws.jsonl").write_text(json.dumps(draw) + '\n{"torn"')
            report = generate(root / "schedule", root / "history", root / "menus", out, root / "acks",
                              arm="uniform32", proposal_limit=None, budget=3)
            self.assertEqual((report["inputs"], report["draws"], report["budget_filled"]), (3, 4, 1))
            self.assertEqual((report["zero_draw_inputs"], report["exhausted_before_budget"]), (1, 2))
            self.assertEqual([json.loads(l)["draws"] for l in (out / "menus.jsonl").read_text().splitlines()],
                             [3, 1, 0])
