"""Regression checks for symmetric rewards and the actual replay gradient."""
import copy
from contextlib import contextmanager
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts import symmetric_rlvr as rl


class OracleFixture:
    def score_group(self, row, texts):
        seen = {}
        discovered = set()
        output = []
        for text in texts:
            typed = text != "bad"
            key = {"a":"K", "b":"K", "unresolved":"K", "teacher":"T"}.get(text)
            prior = seen.get(key, 0)
            seen[key] = prior + 1
            eligible = text in ("a", "b")
            new = eligible and key not in discovered
            if eligible:
                discovered.add(key)
            decision = "first_normalized_nonteacher" if new else "normalized_repeat"
            s = dict(normalized_candidate_sha256=key, prior_occurrences=prior,
                     novelty_decision=decision if eligible else "excluded",
                     unresolved_normalization=text=="unresolved", syntax_reward=.1 if typed else 0.,
                     correctness_reward=float(eligible), untyped_reward=0. if typed else -1.,
                     repeat_reward=-float(typed and prior>0), novelty_reward=2.*new)
            output.append(dict(candidate=text, verification=dict(typed=typed), training_reward=s))
        return output, {}


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(7, 5, dtype=torch.float64)
        self.base = torch.nn.Linear(5, 7, bias=False, dtype=torch.float64)
        self.adapter = torch.nn.Linear(5, 7, bias=False, dtype=torch.float64)
        torch.nn.init.zeros_(self.adapter.weight)
        self.embed.requires_grad_(False)
        self.base.requires_grad_(False)
        self.enabled = True

    def get_input_embeddings(self):
        return self.embed

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
        hidden = self.embed(input_ids[:, logits_to_keep])
        logits = self.base(hidden)
        if self.enabled:
            logits = logits + self.adapter(hidden)
        return SimpleNamespace(logits=logits)


class SymmetryTests(unittest.TestCase):
    def test_group_pool_alignment_and_order(self):
        texts = ["a","b","bad","teacher","unresolved","bad","a"]
        order = [6,0,2,1,4,3,5]
        def entries(xs):
            scores,_ = rl.score_group(OracleFixture(), {}, xs)
            return [(s["reward"],s["training_reward"]["novelty_reward"]) for s in scores]
        first = entries(texts)
        permuted = entries([texts[i] for i in order])
        self.assertEqual(permuted, [first[i] for i in order])
        self.assertEqual(first[0],first[1])
        self.assertEqual(first[0],first[6])
        self.assertAlmostEqual(sum(r[1] for r in first), 2.)
        self.assertEqual(first[2],(-1.,0.))
        self.assertEqual(first[2],first[5])
        self.assertEqual(first[4],(.1-.75,0.))
        self.assertEqual(first[3][1],0.)

    def test_exact_forward_kl_reference_and_analytic_gradient(self):
        logits = torch.tensor([[.2,-.3,1.],[.1,.4,-.9]],dtype=torch.float64,requires_grad=True)
        ref = torch.tensor([[.3,.9,-.4],[.2,-.7,.8]],dtype=torch.float64,requires_grad=True)
        t, beta = .8, .02
        loss, _, kl = rl.objective(logits, ref, torch.tensor([1,0]),0.,beta,t)
        p, q = (logits/t).softmax(-1).detach(), (ref/t).softmax(-1).detach()
        d = (p/q).log()
        self.assertAlmostEqual(kl.item(),(p*d).sum().item(), places=13)
        loss.backward()
        torch.testing.assert_close(logits.grad, beta/t*p*(d-(p*d).sum(-1,keepdim=True)))
        self.assertIsNone(ref.grad)

    def test_rloo_permutation_gradient_and_actual_optimizer_step(self):
        torch.manual_seed(35)
        original = TinyPolicy()
        with torch.no_grad():
            original.adapter.weight.normal_(std=.03)
        tokens = [[2,3],[5],[1,2,3],[3]]
        rewards = [1.,-1.,.1,2.]
        def execute(order):
            model = copy.deepcopy(original)
            opt = torch.optim.AdamW([model.adapter.weight], lr=.01,weight_decay=0.)
            ordered = [rewards[i] for i in order]
            adv = rl.rloo(ordered)
            self.assertAlmostEqual(sum(adv),0.)
            for i,a in zip(order,adv):
                rl.replay(model,[1,4],tokens[i],a,.02,.8,len(tokens))
            gradient = model.adapter.weight.grad.clone()
            self.assertGreater(float(torch.linalg.vector_norm(gradient)),0.)
            opt.step()
            torch.testing.assert_close(original.base.weight,model.base.weight)
            self.assertFalse(torch.equal(original.adapter.weight,model.adapter.weight))
            return gradient,model.adapter.weight
        for a,b in zip(execute([0,1,2,3]),execute([2,0,3,1])):
            torch.testing.assert_close(a,b, atol=1e-12,rtol=1e-12)

    def test_equal_rewards_and_identical_reference_are_exact_noop(self):
        model = TinyPolicy()
        before = model.adapter.weight.detach().clone()
        opt = torch.optim.AdamW([model.adapter.weight], lr=.01, weight_decay=0.)
        self.assertEqual(rl.rloo([1.,1.,1.]),[0.,0.,0.])
        for tokens in ([0],[1,2],[3,4,5]):
            loss,_,kl = rl.replay(model,[1,4],tokens,0.,.02,.8,3)
            self.assertEqual((loss,kl),(0.,0.))
        self.assertEqual(rl.qwen.adapter_update(model,opt),0.)
        torch.testing.assert_close(before,model.adapter.weight,atol=0.,rtol=0.)


if __name__ == "__main__":
    unittest.main()
