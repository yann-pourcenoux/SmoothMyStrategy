"""Module that contains tests for the trading environment."""

import unittest

import numpy as np
import torch
from torchrl.envs.utils import step_mdp

from environment.signal_action import SignalActionEnv
from environment.test.utils import BaseTestEnvironment, create_env
from environment.utils import apply_transforms
from evaluation.metrics import compute_daily_returns


class TestTradingEnv(BaseTestEnvironment, unittest.TestCase):
    """Class to test the base trading environment."""

    environment_class = SignalActionEnv

    def test_action_one_ticker(self):
        """Test when a action has to be performed on an env with only one ticker."""
        batch_size = 2
        env = create_env(self.environment_class, batch_size=batch_size, tickers=["SXR8.DE"])

        tensordict = env.reset()
        # Sell 10% of the portfolio value: the env starts fully invested, without cash
        action = torch.full((batch_size, 1), -0.1, dtype=torch.float32, device=env.device)
        tensordict["action"] = action

        price_day_0 = env.states_per_day[0]["adj_close"]
        num_shares_owned_day_0 = tensordict["num_shares_owned"]
        cash_day_0 = tensordict["cash"]
        value_day_0 = cash_day_0 + torch.sum(
            num_shares_owned_day_0 * price_day_0, dim=-1, keepdim=True
        )
        num_shares_action = action * value_day_0 / price_day_0
        assert torch.all(num_shares_owned_day_0 > -num_shares_action)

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

    def test_transaction_costs(self):
        """A sell pays the cost from its proceeds; a buy of all the cash stays
        solvent."""
        cost_bps = 10.0
        env = create_env(
            self.environment_class,
            batch_size=1,
            tickers=["SXR8.DE"],
            transaction_cost_bps=cost_bps,
        )
        tensordict = env.reset()
        price = tensordict["adj_close"]
        shares = tensordict["num_shares_owned"]

        # Sell half the position
        tensordict["action"] = torch.full((1, 1), -0.5, device=env.device)
        tensordict = step_mdp(env.step(tensordict))
        sold = shares / 2
        expected_cash = sold * price * (1 - cost_bps / 1e4)
        torch.testing.assert_close(tensordict["cash"], expected_cash)

        # Buy as much as possible: the cost limits the shares bought, cash stays >= 0
        cash, price = tensordict["cash"], tensordict["adj_close"]
        shares = tensordict["num_shares_owned"]
        tensordict["action"] = torch.ones((1, 1), device=env.device)
        tensordict = env.step(tensordict)["next"]
        bought = tensordict["num_shares_owned"] - shares
        torch.testing.assert_close(bought, cash / (price * (1 + cost_bps / 1e4)))
        # Float32 rounding on a ~500k cash amount leaves a few cents either way
        assert torch.all(tensordict["cash"].abs() < 1e-6 * cash)

    def test_same_action_same_eur_exposure(self):
        """Test that the same action trades the same EUR amount for ETFs with different
        prices."""
        batch_size = 2
        env = create_env(
            self.environment_class, batch_size=batch_size, tickers=["SXR8.DE", "EUNK.DE"]
        )

        tensordict = env.reset()
        assert not torch.allclose(tensordict["adj_close"][..., 0], tensordict["adj_close"][..., 1])

        # Sell first: the env starts fully invested, so buying needs the cash it frees
        for action_value in (-0.1, 0.01):
            price = tensordict["adj_close"]
            num_shares_owned = tensordict["num_shares_owned"]
            tensordict["action"] = torch.full(
                (batch_size, 2), action_value, dtype=torch.float32, device=env.device
            )
            tensordict = env.step(tensordict)

            eur_traded = (tensordict["next"]["num_shares_owned"] - num_shares_owned) * price
            torch.testing.assert_close(eur_traded[..., 0], eur_traded[..., 1])
            assert torch.all(torch.sign(eur_traded) == action_value / abs(action_value))
            tensordict = step_mdp(tensordict)

    def test_reset_uniform_distribution_is_fractional(self):
        """Test that the uniform reset splits the cash evenly over the tickers, none in
        cash."""
        tickers = ["SXR8.DE", "EUNK.DE", "IS3N.DE"]
        cash = 10_000.0
        env = create_env(self.environment_class, batch_size=1, tickers=tickers, cash=cash)

        tensordict = env.reset()

        expected = torch.tensor([[cash / len(tickers)] * len(tickers) + [0.0]])
        holdings = tensordict["num_shares_owned"] * tensordict["adj_close"]
        torch.testing.assert_close(torch.cat([holdings, tensordict["cash"]], dim=-1), expected)

        # Holding equal weight is the reward benchmark on the first step
        tensordict["action"] = torch.zeros((1, len(tickers)), device=env.device)
        reward = env.step(tensordict)["next", "reward"]
        torch.testing.assert_close(reward, torch.zeros_like(reward), atol=1e-6, rtol=0)

    def test_deposits_and_time_weighted_returns_match_reward(self):
        """Test that the daily TWR of the rollout matches the env reward plus benchmark.

        This locks that monthly deposits show up in the rollout's `cash` and `deposit`
        columns, which `compute_daily_returns` relies on.
        """
        env = create_env(
            self.environment_class,
            batch_size=1,
            tickers=["SXR8.DE", "EUNK.DE"],
            monthly_cash=1000.0,
        )
        env = apply_transforms(env)

        def hold_policy(tensordict):
            tensordict["action"] = torch.zeros(env.action_spec.shape)
            return tensordict

        with torch.no_grad():
            rollout = env.rollout(
                max_steps=env.base_env._num_time_steps, policy=hold_policy, break_when_any_done=True
            )
        df = env.process_rollout(rollout)
        assert (df["deposit"].iloc[1:] > 0).sum() > 1  # Several monthly deposits happened

        reward = rollout["next", "reward"][0, :, 0].numpy()
        price = rollout["adj_close"][0].numpy()
        next_price = rollout["next", "adj_close"][0].numpy()
        benchmark = np.mean(next_price / price, axis=-1)

        expected = np.exp(reward + np.log(benchmark)) - 1
        daily_returns = compute_daily_returns(df).to_numpy()
        np.testing.assert_allclose(daily_returns[1:], expected[:-1], atol=1e-5)
