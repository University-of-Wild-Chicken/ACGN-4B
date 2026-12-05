import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from rl.equality_explorer.qlora_train import completion_nll, return_to_go, sample


class PrefixModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(9, 4)
        self.head = torch.nn.Linear(4, 9)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, attention_mask, use_cache, logits_to_keep):
        prefix = (self.embedding(input_ids) * attention_mask[:,:,None]).cumsum(1)
        return SimpleNamespace(logits=self.head(prefix[:,logits_to_keep]))


class QLoraTrainingTests(unittest.TestCase):
    def test_masked_multirow_loss_and_gradient_match_separate_causal_predictions(self):
        torch.manual_seed(13)
        model = PrefixModel()
        prompts = [[1,2], [3,4,2,8,3]]
        completions = [[4,7,2,8], [6,1]]
        temp = .8
        losses = completion_nll(model,prompts,completions,0,temp)
        weights = torch.tensor([2.,-1.5])
        total = (losses.sum(1)*weights).sum()
        gradient, = torch.autograd.grad(total,model.embedding.weight)
        reference = []
        for p, c in zip(prompts,completions):
            prefix = p.copy()
            terms = []
            for target in c:
                logits = model.head(model.embedding(torch.tensor(prefix)).sum(0))
                terms.append(-F.log_softmax(logits/temp,dim=0)[target])
                prefix.append(target)
            reference.append(torch.stack(terms).sum())
        reference = torch.stack(reference)
        expected, = torch.autograd.grad((reference*weights).sum(),model.embedding.weight)
        torch.testing.assert_close(losses.sum(1),reference)
        torch.testing.assert_close(gradient,expected)

    def test_generation_retains_first_eos_or_full_truncation_and_scores_only_emitted_tokens(self):
        model = PrefixModel()
        model.generation_config = SimpleNamespace(eos_token_id=[6,8])
        prompt = [5,4]
        scores = [torch.arange(27,dtype=torch.float32).reshape(3,9)/7+j for j in range(3)]
        seq = torch.tensor([[5,4,3,8,0],[5,4,6,0,0],[5,4,1,2,3]])
        def generate(**kwargs):
            self.assertEqual(kwargs["temperature"], .8)
            self.assertEqual((kwargs["do_sample"],kwargs["num_beams"],kwargs["top_k"],kwargs["top_p"]), (True,1,0,1.))
            self.assertEqual(kwargs["eos_token_id"],[6,8])
            return SimpleNamespace(sequences=seq,scores=scores)
        model.generate = generate
        tokenizer = SimpleNamespace(pad_token_id=0,eos_token_id=8,decode=lambda x,**kwargs: " ".join(map(str,x)))
        args = SimpleNamespace(samples=3,max_new_tokens=3,max_length=5,temperature=.8)
        with patch("torch.autocast",return_value=__import__("contextlib").nullcontext()):
            texts,ids,stops,lps=sample(model,tokenizer,prompt,args,11,record_probs=True)
        self.assertEqual(ids,[[3,8],[6],[1,2,3]])
        self.assertEqual(texts,["3","","1 2 3"])
        self.assertEqual(stops,[True,True,False])
        expected = [sum(F.log_softmax(scores[j][i],dim=-1)[token].item() for j,token in enumerate(ts))
                    for i,ts in enumerate(ids)]
        torch.testing.assert_close(torch.tensor(lps),torch.tensor(expected))

    def test_return_to_go_conditions_baseline_only_on_prior_groups(self):
        self.assertEqual(return_to_go([2.,1.,-1.],.25),[1.25,-.5,-1.25])


if __name__ == "__main__":
    unittest.main()
