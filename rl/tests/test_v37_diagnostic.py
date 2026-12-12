"""Fully synthetic prompts and receipts. These tests never load held-out inputs or a model."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from frontier_meter import FIELDS
from residual_search import Screen
from rl.equality_explorer.train import stable_seed
import v37_diagnostic as driver
import v37_feedback as fb

ROW = dict(id="target", input_key="K", group="g", source="some S0", context="sig S0 {}", origin="alloy4fun")
MODEL = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=0))


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, **kw):
        return list(map(ord, text))

    def decode(self, ids, **kw):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, **kw):
        return self.encode(messages[-1]["content"])


class Bank:
    def search(self, row):
        return [
            dict(
                input_key=str(n),
                example_id=f"demo-{n}",
                context="sig S8 {}",
                source="no S8",
                candidate="not some S8",
                group=f"other-{n}",
            )
            for n in (1, 2)
        ]


def model_draw(slot=1, text="no S0", **kw):
    row = dict(
        stage="model",
        input_key="K",
        ordinal=slot,
        model_ordinal=slot,
        typed=True,
        reason="scope3_rejected",
        normalized_candidate=text,
        candidate=text,
        discovery=False,
        possible_discovery=False,
        generation=dict(token_ids=Tokenizer().encode(text) + [0], stopped=True),
        verification=dict(solver="sat4j", status="COUNTEREXAMPLE", counterexample=True),
    )
    row.update(kw)
    return row


def policy(arm="diagnostic"):
    return fb.FeedbackPolicy(MODEL, Tokenizer(), Bank(), True, "all-sampled", 7497, arm=arm)


def make_arm(path):
    """Build a tiny synthetic chronological ledger for the real independent mask auditor."""
    agent = policy()
    fields = {k: 0 for k in FIELDS}
    events = []
    for slot in range(1, 9):
        neural = slot <= 2
        label = "frontier-bm25-v1" if neural else "frontier-distinct-v1"
        seed = stable_seed(7497, label, "K", slot)
        if neural:
            d = model_draw(slot, text=("no S0" if slot == 1 else "one S0"))
            ids, demos, width, _ = agent.prompt(ROW, [], {}, slot)
            _, masks = agent.exclusion("K", [], with_receipt=True)
            d["generation"].update(
                prompt_sha256=fb.prompt_digest(ids),
                prompt_tokens=len(ids),
                bm25_example_ids=demos,
                known_pivots=0,
                conditioning_parent_key=None,
                conditioning_parent_slot=0,
                conditioning_parent_depth=0,
                model_ordinal=slot,
                seed=seed,
                decoder_batch=slot,
                padded_width=width,
                batch_size=1,
                batch_gpu_s=1,
                diagnostic=agent.receipts.pop(("K", slot)),
                **masks,
            )
            agent.observe(d)
        else:
            d = dict(
                stage="exhausted",
                input_key="K",
                ordinal=slot,
                model_ordinal=None,
                normalized_candidate=None,
                candidate=None,
                discovery=False,
            )
        d.update(
            id="target",
            seed=seed,
            residual_slot=slot,
            wall_s=1,
            gpu_s=int(neural),
            cumulative_sat_calls=0,
            cumulative_gpu_s=min(2, slot),
            inclusive_cumulative_gpu_s=min(2, slot),
            inclusive_cumulative_wall_s=slot,
            cumulative_wall_s=slot,
            **fields,
        )
        events.append(d)
    driver.write(path / "allocation.json", [dict(input_key="K", id="target", draws=2)])
    driver.write(
        path / "protocol.json",
        dict(
            arm="diagnostic",
            seed=7497,
            allocation_seed=7493,
            registered_protocol_sha256="reg",
            model_metadata=dict(eos_ids=[0], condition="frontier", exclusion="all-sampled"),
            allocation_sha256=driver.digest(path / "allocation.json"),
            batch_size=8,
            cpu_draws_sha256="cpu",
        ),
    )
    return events


def replay(path, events):
    driver.native.publish_rows(path / "draws.jsonl.gz", events)
    driver.write(
        path / "summary.json",
        dict(
            **{k: 0 for k in FIELDS},
            complete=True,
            complete_dataset=True,
            model_draws=2,
            gpu_s=2,
            actual_elapsed_wall_s=8,
            inclusive_startup_wall_s=0,
            startup_gpu_s=0,
            protocol_sha256=driver.digest(path / "protocol.json"),
            draws_sha256=driver.digest(path / "draws.jsonl.gz"),
        ),
    )
    screen = Screen({}, dict(draws_sha256="cpu"), [ROW], {"K": []}, {"K": 2}, {}, {})
    return fb.audit_prompts(screen, path, Tokenizer(), {0}, Bank(), "reg")


class Diagnostics(unittest.TestCase):
    def test_cohort_restriction_preserves_doses(self):
        items = [ROW, dict(ROW, id="other", input_key="J")]
        plan = [{"id": r["id"], "input_key": r["input_key"], "draws": 12 + i} for i, r in enumerate(items)]
        keys = {"K": 12, "J": 13}
        full = Screen({}, {}, items, keys, keys, keys, keys)
        subset = driver.restrict(full, plan[1:])
        self.assertEqual(subset.budgets, {"J": 13})
        self.assertEqual(subset.prefix, {"J": 13})
        for malformed in (list(reversed(plan)), [dict(plan[0], draws=13)]):
            with self.assertRaises(ValueError):
                driver.restrict(full, malformed)

    def test_feedback_grounded_in_verdict(self):
        self.assertEqual(fb.failure(model_draw())["tag"], "SAT counterexample")
        collapsed = model_draw(
            reason="candis", verification=dict(accepted=True, counterexample=False, canonical_equal=True)
        )
        self.assertEqual(fb.failure(collapsed)["tag"], "collapsed by CanDis")
        self.assertEqual(fb.failure(dict(collapsed, reason="input"))["tag"], "same as the input")
        self.assertEqual(fb.failure(dict(collapsed, reason="teacher"))["tag"], "known rewrite")
        self.assertEqual(fb.failure(dict(collapsed, verification=None))["tag"], "unverified attempt")
        self.assertEqual(
            fb.failure(dict(collapsed, verification=None, evidence_ordinal=1))["tag"], "repeated attempt"
        )
        self.assertEqual(
            fb.failure(model_draw(verification=None, scopes4_5=[model_draw()["verification"]]))["tag"],
            "SAT counterexample",
        )
        self.assertIsNone(fb.failure(model_draw(possible_discovery=True)))
        self.assertIsNone(fb.failure(model_draw(discovery=True)))

    def test_history_clears_on_neural_success(self):
        stream = [
            model_draw(),
            {"stage": "pivot"},
            model_draw(3, input_key="other"),
            model_draw(4, discovery=True),
            model_draw(5),
        ]
        contexts = [note for _, note in fb.feedback_plan(stream, True)]
        self.assertEqual(contexts, [None, None, fb.failure(stream[0]), None])
        self.assertTrue(all(note is None for _, note in fb.feedback_plan(stream, False)))

    def test_feedback_exact_attempt_and_pivot(self):
        a, b = policy(), policy("control")
        self.assertEqual(a.prompt(ROW, [], {}, 1), b.prompt(ROW, [], {}, 1))
        prior = model_draw()
        a.observe(prior)
        b.observe(prior)
        pivot = dict(key="found", candidate="not no S0", slot=2, depth=1)
        ids, demos, width, parent = a.prompt(ROW, [pivot], pivot, 3)
        self.assertEqual(parent, pivot)
        self.assertEqual(a.receipts["K", 3]["mode"], "feedback-with-pivot")
        self.assertIn("SAT counterexample", a.tokenizer.decode(ids))
        self.assertIn("\nno S0\n", a.tokenizer.decode(ids))
        self.assertIn("not no S0", a.tokenizer.decode(ids))
        self.assertEqual((demos, width), b.prompt(ROW, [pivot], pivot, 3)[1:3])
        self.assertEqual(b.receipts["K", 3], dict(mode="base"))
        self.assertTrue(a.exclusion("K", []).contains(a.encode("no S0")))

    def test_overflow_never_truncates_or_drops_examples(self):
        agent = policy()
        base = agent.prompt(ROW, [], {}, 1)
        agent.last["K"] = fb.failure(model_draw(text="z" * 300))
        self.assertEqual(agent.prompt(ROW, [], {}, 2), base)
        self.assertEqual(agent.receipts["K", 2]["mode"], "omitted-length")
        agent.last["K"] = fb.failure(model_draw())
        pivot = dict(key="too-long", candidate="x" * 220, slot=2, depth=1)
        _, demos, width, parent = agent.prompt(ROW, [pivot], pivot, 3)
        self.assertEqual((demos, width), base[1:3])
        self.assertIsNone(parent)
        self.assertEqual(agent.receipts["K", 3]["mode"], "feedback")

    def test_covariates_are_overlapping_and_bounded(self):
        tree = [
            "qt:ALL",
            ["decl:2:false:false:false", ["sig:S0"]],
            ["JOIN", ["CLOSURE", ["field:F"]], ["sig:S0"]],
        ]
        shape = driver.shape(tree)
        self.assertEqual((shape["binders"], shape["joins"], shape["closures"]), (2, 1, 1))
        f = dict(
            **shape,
            source_tokens=97,
            eligible_neighbors=1,
            comparable_trigrams=1,
            shown_demos=2,
            shared_trigrams=0,
            distinct_accepted_keys=3,
            collapsed_keys=3,
        )
        self.assertEqual(
            set(driver.flags(f)),
            {
                "closure",
                "multiple_binders",
                "source_over_decode_horizon",
                "no_shared_source_trigram",
                "all_observed_keys_collapsed",
            },
        )
        self.assertNotIn("all_observed_keys_collapsed", driver.flags(dict(f, collapsed_keys=2)))
        self.assertNotIn("source_over_decode_horizon", driver.flags(dict(f, source_tokens=96)))

    def test_prompt_evidence_and_causal_blocking(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            events = make_arm(path)
            report = replay(path, events)
            self.assertEqual(report["feedback_tags"], {"SAT counterexample": 1})
            self.assertEqual(report["unconditional_first"], 1)
            for key in ("prompt_sha256", "sampled_source_slots", "blocked_tokens_sha256", "diagnostic"):
                bad = deepcopy(events)
                bad[1]["generation"][key] = None
                with self.assertRaises(ValueError):
                    replay(path, bad)
            bad = deepcopy(events)
            bad[0]["verification"] = None
            with self.assertRaises(ValueError):
                replay(path, bad)

    def test_paired_batches_must_match(self):
        with TemporaryDirectory() as tmp:
            events = make_arm(Path(tmp))
            control = deepcopy(events)
            control[1]["generation"]["diagnostic"] = {"mode": "base"}
            fb.matched_batches(control, events)
            for key in ("seed", "bm25_example_ids", "padded_width", "decoder_batch", "prompt_sha256"):
                bad = deepcopy(events)
                bad[0]["generation"][key] = None
                with self.assertRaises(ValueError):
                    fb.matched_batches(control, bad)


if __name__ == "__main__":
    unittest.main()
