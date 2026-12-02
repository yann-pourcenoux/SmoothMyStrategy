"""Module that contains tests for the weight action environment."""

import unittest

import torch

from environment.test.utils import BaseTestEnvironment, create_env
from environment.weight_action import WeightActionEnv


class TestWeightActionEnv(BaseTestEnvironment, unittest.TestCase):
    """Class to test the WeightAction environment."""

    environment_class = WeightActionEnv

    def test_action_one_ticker(self):
        """Test when a action has to be performed on an env with one ticker and
        artificial weights."""
        batch_size = 2
        fake_divider = 2
        env = create_env(self.environment_class, batch_size=batch_size, tickers=["SXR8.DE"])

        tensordict = env.reset()
        action = torch.ones((batch_size, 1), dtype=torch.float32, device=env.device)
        action = action / fake_divider  # To simulate the weight in a portfolio allocation strategy
        tensordict["action"] = action

        price_day_0 = env.states_per_day[0]["adj_close"]
        num_shares_owned_day_0 = tensordict["num_shares_owned"]
        cash_day_0 = tensordict["cash"]
        value_day_0 = cash_day_0 + torch.sum(
            num_shares_owned_day_0 * price_day_0, dim=-1, keepdim=True
        )

        cash_day_1 = cash_day_0 / fake_divider
        num_shares_owned_day_1 = num_shares_owned_day_0 + cash_day_0 / fake_divider / price_day_0
        price_day_1 = env.states_per_day[1]["adj_close"]
        value_day_1 = cash_day_1 + torch.sum(
            num_shares_owned_day_1 * price_day_1, dim=-1, keepdim=True
        )

        reward = torch.log(value_day_1 / value_day_0) - torch.log(price_day_1 / price_day_0)

        tensordict = env.step(tensordict)

        torch.testing.assert_close(tensordict["next"]["reward"], reward)
        torch.testing.assert_close(tensordict["next"]["cash"], cash_day_1)
        torch.testing.assert_close(tensordict["next"]["num_shares_owned"], num_shares_owned_day_1)

    def test_weights_above_one_are_normalised(self):
        """Weights summing above 1 are scaled down so equal weights give equal EUR
        allocations, whatever the prices, and nothing is sold."""
        batch_size = 2
        env = create_env(
            self.environment_class,
            batch_size=batch_size,
            tickers=["SXR8.DE", "EUNK.DE", "IS3N.DE"],
        )

        tensordict = env.reset()
        tensordict["action"] = torch.full(
            (batch_size, 3), 0.5, dtype=torch.float32, device=env.device
        )
        price_day_0 = env.states_per_day[0]["adj_close"]
        cash_day_0 = tensordict["cash"]
        num_shares_owned_day_0 = tensordict["num_shares_owned"]

        tensordict = env.step(tensordict)

        shares_bought = tensordict["next"]["num_shares_owned"] - num_shares_owned_day_0
        eur_spent = shares_bought * price_day_0
        assert torch.all(shares_bought >= 0)
        torch.testing.assert_close(eur_spent, (cash_day_0 / 3).expand_as(eur_spent))
        torch.testing.assert_close(
            tensordict["next"]["cash"], torch.zeros_like(cash_day_0), atol=1e-2, rtol=0
        )
