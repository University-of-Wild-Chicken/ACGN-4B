"""CPU-only checks for synchronous masked RLOO, the expert split and checkpoint replay."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from rl.equality_explorer.exclusion_decode import CompletionHistory, ExcludingSampler
import symmetric_rlvr
import v37_hard_policy as policy
import v37_hard_train as train


class GroupTests(unittest.TestCase):
    def compare(self, logits):
        steps, size, vocab = logits.shape
        stops = {vocab - 2, vocab - 1}
        seeds = list(range(17, 17 + size))
        parallel = policy.GroupSampler(seeds, 2, steps, stops, 0.8, "cpu")
        for t in range(steps):
            parallel(torch.zeros(size, t + 2), logits[t].clone())
        sequential = []
        history = CompletionHistory(steps)
        for i, seed in enumerate(seeds):
            sampler = ExcludingSampler([history], [seed], 2, steps, stops, 0.8, "cpu")
            path = []
            for t in range(steps):
                scores = sampler(torch.tensor([[0, 0] + path]), logits[t, i : i + 1].clone())
                path.append(scores.argmax().item())
                if path[-1] in stops:
                    break
            history.add(path[:-1] if path[-1] in stops else path)
            sequential.append(path)
        self.assertEqual(parallel.paths, sequential)
        self.assertEqual(parallel.masks, policy.replay_masks(sequential, stops, steps))
        return sequential, parallel.masks

    def test_parallel_group_exactly_matches_sequential_reference(self):
        g = torch.Generator().manual_seed(99)
        for _ in range(12):
            self.compare(torch.randn(5, 8, 6, generator=g))

    def test_immediate_eos_malformed_and_cap(self):
        # Force an empty first completion. Every later row must mask both EOS IDs.
        logits = torch.zeros(2, 8, 14)
        logits[0, :, 12:] = 80
        logits[0, :, 0] = 40
        logits[1, :, 2] = 40
        seq, masks = self.compare(logits)
        self.assertIn(seq[0], ([12], [13]))
        self.assertEqual(seq[1], [0, 2])
        self.assertEqual(masks[2], [[0, [12, 13]], [1, [2]]])
        with self.assertRaisesRegex(ValueError, "Repeated completion"):
            policy.replay_masks([[3, 12], [3, 13]], {12, 13}, 2)
        with self.assertRaisesRegex(ValueError, "Repeated completion"):
            policy.replay_masks([[3, 4], [3, 4]], {12, 13}, 2)

    def test_sparse_objective_matches_pruned_vocabulary_and_gradient(self):
        g = torch.Generator().manual_seed(74)
        logits = torch.randn(3, 5, dtype=torch.float64, generator=g, requires_grad=True)
        ref = torch.randn(3, 5, dtype=torch.float64, generator=g, requires_grad=True)
        labels = torch.tensor([2, 3, 1])
        masks = [[0, [1, 3]], [2, [4]]]
        actual = policy.masked_objective(logits, ref, labels, masks, 0.72, 0.02, 0.8)
        terms = []
        for i, label in enumerate(labels):
            keep = [v for v in range(5) if v not in dict(masks).get(i, [])]
            terms.append(
                symmetric_rlvr.objective(
                    logits[i : i + 1, keep],
                    ref[i : i + 1, keep],
                    torch.tensor([keep.index(label)]),
                    0.72,
                    0.02,
                    0.8,
                )
            )
        expected = [sum(parts) for parts in zip(*terms, strict=True)]
        torch.testing.assert_close(torch.stack(actual), torch.stack(expected))
        (expected_grad,) = torch.autograd.grad(expected[0], logits)
        actual[0].backward()
        self.assertIsNone(ref.grad)
        torch.testing.assert_close(logits.grad, expected_grad)
        self.assertEqual(logits.grad[0, 1].item(), 0.0)
        self.assertEqual(logits.grad[2, 4].item(), 0.0)

    def test_zero_kl_at_equal_masked_policy(self):
        logits = torch.randn(2, 6, requires_grad=True)
        obj, _, kl = policy.masked_objective(
            logits, logits.detach(), torch.tensor([0, 1]), [[1, [2, 3, 4]]], 0.0, 0.02, 0.8
        )
        obj.backward()
        self.assertEqual(kl.item(), 0.0)
        self.assertEqual(logits.grad.abs().max().item(), 0.0)

    def test_rejection_never_gets_positive_advantage(self):
        scores = [dict(reward=-1.0, can_reinforce=False)] * 6 + [
            dict(reward=0.1, can_reinforce=False),
            dict(
                reward=2.1,
                can_reinforce=True,
                eligible=True,
                blocked=False,
                pooled_stress_veto=False,
                verification=dict(typed=True, accepted=True, counterexample=False),
            ),
        ]
        raw, clipped = policy.advantages(scores)
        self.assertGreater(raw[-2], 0)
        self.assertEqual(clipped[-2], 0.0)
        self.assertEqual(raw[-1], clipped[-1])
        scores[-1]["verification"]["counterexample"] = True
        with self.assertRaises(ValueError):
            policy.advantages(scores)


class TrainingGuardTests(unittest.TestCase):
    @staticmethod
    def row(i):
        return dict(
            id=str(i),
            split="train",
            input_key=str(i),
            source="some S0",
            group="graphs/inv1",
            source_norm="s",
            teacher_keys=["t"],
            context="sig S0 {}",
            origin="alloy4fun",
            status="dead",
        )

    def test_reject_easy_teachers_and_single_escape_experts(self):
        schedule = [self.row(i) for i in range(train.STEPS)]
        registered = {r["input_key"]: r for r in schedule}
        demos = [
            {
                **schedule[0],
                "candidate": f"alt {i}",
                "normalized_candidate": f"k{i}",
                "rejected_attempt": "previous" if i else None,
            }
            for i in range(2)
        ]
        train.data_checks(schedule, demos, registered)
        for bad in (
            [demos[0]],
            [demos[0], {**demos[1], "normalized_candidate": "k0"}],
            [demos[0], {**demos[1], "normalized_candidate": "t"}],
            [demos[0], {**demos[1], "source": "held-out"}],
        ):
            with self.assertRaises(ValueError):
                train.data_checks(schedule, bad, registered)
        with self.assertRaises(ValueError):
            train.data_checks(schedule, demos, {**registered, "0": {**schedule[0], "status": "multihop"}})

    def test_same_rl_steps_after_expert_iteration(self):
        a = list(train.trajectory("hard-a", [10, 11], list(range(5))))
        b = list(train.trajectory("hard-b", [10, 11], list(range(5))))
        self.assertEqual(a, b[2:])
        self.assertEqual(b[:2], [("rest", 1, [0, 1, 2, 3]), ("rest", 2, [4])])

    def test_rejection_conditioning_does_not_change_query_or_reveal_target(self):
        queries, users = [], []

        class Index:
            def search(self, row):
                queries.append(row["source"])
                return [
                    dict(
                        example_id="e",
                        group="other",
                        input_key="other",
                        context="D",
                        source="P",
                        candidate="Q",
                    )
                ]

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                users.append(messages[-1]["content"])
                return [1, 2]

            def encode(self, text, **kwargs):
                return [6]

            eos_token_id = 12

        source = self.row(0)
        demo = dict(**source, rejected_attempt="BAD", candidate="SECRET", normalized_candidate="r")
        shown = train.prepare_inputs(Tokenizer(), {12, 13}, Index(), [source], [demo])
        self.assertEqual(queries, [source["source"]] * 2)
        self.assertNotIn("BAD", users[0])
        self.assertIn("BAD", users[1])
        self.assertNotIn("SECRET", str(users))
        self.assertEqual(shown[1][0][2]["target_ids"], [6, 12])

    def test_resume_checks_exact_prefix_and_preserves_uncommitted_suffix(self):
        prefix = b'{"step":1}\n'
        state = dict(progress=dict(completed=1), offset=len(prefix), ledger_sha256=sha256(prefix).hexdigest())
        with TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger"
            ledger.write_bytes(prefix + b"interrupted")
            stats = train.restore_ledger(ledger, state)
            self.assertEqual(stats["bytes"], len(b"interrupted"))
            self.assertEqual(ledger.read_bytes(), prefix)
            self.assertEqual(next(Path(tmp).glob("*.partial")).read_bytes(), b"interrupted")
            self.assertIsNone(train.restore_ledger(ledger, state))
            ledger.write_bytes(prefix.replace(b"1", b"2"))
            with self.assertRaises(ValueError):
                train.restore_ledger(ledger, state)


class ToyEndToEndTests(unittest.TestCase):
    """Use no real weights or GPU. Exercise PEFT, the Qwen3.5 cache and optimizer restart."""

    def test_tiny_qwen_checkpoint_matches_uninterrupted_training(self):
        from peft import LoraConfig, get_peft_model
        from safetensors.torch import load_file
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        from rl.equality_explorer.qlora_oracle import input_key
        from v37_hard_reward import HardOracle

        tok = SimpleNamespace(
            pad_token_id=0, eos_token_id=22, decode=lambda ids, **kwargs: " ".join(map(str, ids))
        )
        stops = {22, 23}

        def loader(settings, receipt):
            self.assertEqual(settings.stage, "rl")
            self.assertIsNone(settings.adapter)
            self.assertEqual(receipt, train.digest(train.RECEIPT))
            cfg = Qwen3_5TextConfig(
                vocab_size=24,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                layer_types=["linear_attention", "full_attention"],
                linear_conv_kernel_dim=4,
                linear_key_head_dim=8,
                linear_value_head_dim=8,
                linear_num_key_heads=1,
                linear_num_value_heads=2,
                pad_token_id=0,
                eos_token_id=[22, 23],
                bos_token_id=1,
            )
            base = Qwen3_5ForCausalLM(cfg).cpu()
            lora = LoraConfig(
                r=settings.rank,
                lora_alpha=2 * settings.rank,
                target_modules=list(train.qwen.ATTENTION_MLP),
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base, lora)
            self.assertTrue(all(p.device.type == "cpu" for p in model.parameters()))
            return model, tok, {}

        groups = []
        for i in range(2):
            row = TrainingGuardTests.row(i)
            row["source"] = ["some S0", "no S0"][i]
            row["input_key"] = input_key(row)
            groups.append((row, [2, 3, 4 + i], dict(id=row["id"], input_key=row["input_key"])))
        demos = [(row, prompt, dict(**receipt, target_ids=[4, 22])) for row, prompt, receipt in groups]

        class Oracle(HardOracle):
            def __init__(self):
                ExitStack.__init__(self)
                self.repeat_scale, self.visited, self.calls = 1.0, set(), 0
                self.refs = {
                    r["input_key"]: dict(
                        source=r["source_norm"], teachers=r["teacher_keys"], members=[r["id"]]
                    )
                    for r, _, _ in groups
                }

            def __enter__(self):
                return self

            def meter(self):
                return dict(sat_calls=self.calls)

            def score(self, row, text, ref):
                accept = self.calls % 8 == 0
                self.calls += 1
                return dict(
                    candidate=text,
                    normalized_candidate=sha256(text.encode()).hexdigest(),
                    verification=dict(typed=True, accepted=accept, counterexample=not accept),
                    blocked=False,
                    stress_required=False,
                    eligible=accept,
                    quality=dict(proved=True, nontrivial=True) if accept else None,
                )

        old_update = train.update

        def interrupt(*args):
            result = old_update(*args)
            if result["stage"] == "rl" and result["step"] == 2:
                raise InterruptedError("power loss before commit")
            return result

        with TemporaryDirectory() as tmp, ExitStack() as scope:
            torch_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            scope.callback(torch.set_num_threads, torch_threads)
            scope.enter_context(
                patch.dict(
                    train.SETTINGS,
                    steps=2,
                    rank=2,
                    max_new_tokens=5,
                    max_length=64,
                    pivot_reserve=3,
                    checkpoint_every=1,
                )
            )
            scope.enter_context(
                patch.multiple(
                    train,
                    STEPS=2,
                    HardOracle=Oracle,
                    device_time=lambda fn: (fn(), 0.1),
                    validate_model=lambda *a, **kw: None,
                )
            )
            scope.enter_context(patch.object(train.qwen, "load_model", loader))
            scope.enter_context(
                patch.multiple(
                    torch.cuda,
                    get_rng_state=lambda: None,
                    set_rng_state=lambda state: None,
                    max_memory_allocated=lambda: 0,
                )
            )
            study = Path(tmp)
            train.qwen.write_json(study / "design.json", {"test": True})
            uninterrupted, resumed = study / "all", study / "resume"
            manifest = train.recipe(study, "hard-b", [r for r, _, _ in groups])
            jobs = list(train.trajectory("hard-b", groups, demos))
            direct = study / "direct"
            direct_manifest = train.recipe(study, "hard-a", [r for r, _, _ in groups])
            direct_jobs = list(train.trajectory("hard-a", groups, demos))
            train.train(direct, study, direct_manifest, False, direct_jobs, stops)
            train.audit(direct, direct_jobs, direct_manifest, tok, stops)
            train.train(uninterrupted, study, manifest, False, jobs, stops)
            a, b = [train.read(p / "report.json") for p in (direct, uninterrupted)]
            self.assertEqual(a["info"]["initial_adapter"], b["info"]["initial_adapter"])
            self.assertIsNone(a["rest_adapter_sha256"])
            self.assertNotEqual(a["adapter_sha256"], b["adapter_sha256"])
            with patch.object(train, "update", interrupt):
                with self.assertRaises(InterruptedError):
                    train.train(resumed, study, manifest, False, jobs, stops)
            train.train(resumed, study, manifest, True, jobs, stops)
            for out in (uninterrupted, resumed):
                train.audit(out, jobs, manifest, tok, stops)
                report = train.read(out / "report.json")
                self.assertEqual(report["updates"], 2)
                self.assertEqual(report["rest_updates"], 1)
                self.assertEqual(report["sat_calls"], 16)
                self.assertEqual(report["zero_gradient_steps"], 0)
                self.assertEqual(len(report["resumptions"]), int(out == resumed))
            first, second = [
                load_file(p / "adapter/adapter_model.safetensors") for p in (uninterrupted, resumed)
            ]
            self.assertEqual(train.parameter_digest(first), train.parameter_digest(second))
            for a, b in zip(
                train.rows(uninterrupted / "training.jsonl"),
                train.rows(resumed / "training.jsonl"),
                strict=True,
            ):
                for key in ("seconds", "wall_s", "cuda_s"):
                    del a[key], b[key]
                self.assertEqual(a, b)
            train.publish(resumed, study / "sealed", jobs, manifest, tok, stops)
            train.validate(study / "sealed")


if __name__ == "__main__":
    unittest.main()
