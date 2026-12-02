"""Module that contains tests for the trading environment."""

import unittest

import torch

from environment.signal_action import SignalActionEnv
from environment.test.utils import BaseTestEnvironment, create_env


class TestTradingEnv(BaseTestEnvironment, unittest.TestCase):
    """Class to test the base trading environment."""

    environment_class = SignalActionEnv

    def test_action_one_ticker(self):
        """Test when a action has to be performed on an env with only one ticker."""
        batch_size = 2
        env = create_env(self.environment_class, batch_size=batch_size, tickers=["SXR8.DE"])

        tensordict = env.reset()
        # Invest 10% of the portfolio value
        action = torch.full((batch_size, 1), 0.1, dtype=torch.float32, device=env.device)
        tensordict["action"] = action

        price_day_0 = env.states_per_day[0]["adj_close"]
        num_shares_owned_day_0 = tensordict["num_shares_owned"]
        cash_day_0 = tensordict["cash"]
        value_day_0 = cash_day_0 + torch.sum(
            num_shares_owned_day_0 * price_day_0, dim=-1, keepdim=True
        )
        num_shares_action = action * value_day_0 / price_day_0
        assert torch.all(cash_day_0 > num_shares_action * price_day_0)

        cash_day_1 = cash_day_0 - price_day_0 * num_shares_action
        num_shares_owned_day_1 = num_shares_owned_day_0 + num_shares_action
        price_day_1 = env.states_per_day[1]["adj_close"]
        value_day_1 = cash_day_1 + torch.sum(
            num_shares_owned_day_1 * price_day_1, dim=-1, keepdim=True
        )

        reward = torch.log(value_day_1 / value_day_0) - torch.log(price_day_1 / price_day_0)

        tensordict = env.step(tensordict)

        torch.testing.assert_close(tensordict["next"]["reward"], reward)
        torch.testing.assert_close(tensordict["next"]["cash"], cash_day_1)
        torch.testing.assert_close(tensordict["next"]["num_shares_owned"], num_shares_owned_day_1)

    def test_same_action_same_eur_exposure(self):
        """Test that the same action trades the same EUR amount for ETFs with different
        prices."""
        batch_size = 2
        env = create_env(
            self.environment_class, batch_size=batch_size, tickers=["SXR8.DE", "EUNK.DE"]
        )

        tensordict = env.reset()
        price_day_0 = env.states_per_day[0]["adj_close"]
        assert not torch.allclose(price_day_0[..., 0], price_day_0[..., 1])

        for action_value in (0.1, -0.01):
            tensordict = env.reset()
            num_shares_owned_day_0 = tensordict["num_shares_owned"]
            tensordict["action"] = torch.full(
                (batch_size, 2), action_value, dtype=torch.float32, device=env.device
            )
            tensordict = env.step(tensordict)

            eur_traded = (
                tensordict["next"]["num_shares_owned"] - num_shares_owned_day_0
            ) * price_day_0
            torch.testing.assert_close(eur_traded[..., 0], eur_traded[..., 1])
            assert torch.all(torch.sign(eur_traded) == action_value / abs(action_value))
