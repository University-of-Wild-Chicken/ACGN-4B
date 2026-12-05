from itertools import product
import math
import unittest
from unittest.mock import patch

import torch

from rl.equality_explorer.open_novelty import reward_gradient


class GroupRewardGradientTests(unittest.TestCase):
    @patch("rl.equality_explorer.open_novelty.trajectory_scores")
    def test_policy_update_matches_exact_gradient_for_eight_dependent_rewards(self, trajectory_scores):
        # Both edits are correct; only edit 1 is eligible for the one-time bonus.
        probability = .65
        model = torch.nn.Module()
        model.logit = torch.nn.Parameter(torch.tensor(math.log(probability / (1 - probability)),
                                                      dtype=torch.float64))

        def score_edits(model, prompts, edits, temperature):
            signs = model.logit.new_tensor([1 if edit else -1 for edit in edits])
            log_probs = torch.nn.functional.logsigmoid(model.logit * signs)
            return log_probs, torch.zeros_like(log_probs), None

        trajectory_scores.side_effect = score_edits
        for increasing in (False, True):
            exact = estimated = historical = 0.
            for draws in product((0, 1), repeat=8):
                seen = [0, 0]
                rewards = []
                for edit in draws:
                    prior = seen[edit]
                    repeat_cost = float(prior > 0)
                    if increasing and prior:
                        # Adaptive scorer with its scale frozen at 1.25 for this group.
                        repeat_cost = min(2., 1.25 * (2. - 1. / prior))
                    rewards.append(1.1 + 2 * int(edit == 1 and prior == 0) - repeat_cost)
                    seen[edit] += 1

                # Differentiate P(sequence) * mean(group reward) directly.
                mass = probability ** seen[1] * (1 - probability) ** seen[0]
                exact += mass * (seen[1] - len(draws) * probability) * sum(rewards) / len(draws)
                model.zero_grad()
                reward_gradient(model, None, draws, rewards, .4, 1., 3, return_to_go=True)
                estimated -= mass * model.logit.grad.item()
                if not increasing:
                    model.zero_grad()
                    reward_gradient(model, None, draws, rewards, .4, 1., 3)
                    historical -= mass * model.logit.grad.item()
            self.assertAlmostEqual(estimated, exact, places=7)
            if not increasing:
                self.assertLess(exact, 0.)
                self.assertAlmostEqual(historical, .057078925, places=7)
