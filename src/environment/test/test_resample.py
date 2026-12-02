"""Tests for drawing the episode tickers from the pool at every reset."""

import unittest

import torch
from torchrl.envs.utils import check_env_specs

from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env

POOL = ["EUNK.DE", "EXS1.DE", "IS3N.DE", "SXR8.DE"]


class TestResampleTickers(unittest.TestCase):
    """Test the per-episode draw of tickers."""

    def test_resets_draw_different_sets(self):
        """Resets draw sets of the configured size, not always the same one."""
        env = create_env(
            SignalActionEnv,
            batch_size=2,
            tickers=POOL,
            resample_tickers=True,
            num_tickers_per_episode=2,
        )
        check_env_specs(env)
        env.set_seed(0)
        draws = set()
        for _ in range(10):
            tensordict = env.reset()
            tickers = tuple(env._tickers)
            assert len(set(tickers)) == 2 and set(tickers) <= set(POOL)
            assert tensordict["adj_close"].shape == (2, 2)
            assert tensordict["weights"].shape == (2, 3)
            draws.add(tickers)
        assert len(draws) > 1

        # Same seed, same draws
        env.set_seed(0)
        env.reset()
        first_draw = tuple(env._tickers)
        env.set_seed(0)
        env.reset()
        assert tuple(env._tickers) == first_draw

    def test_pool_equal_to_draw_matches_fixed_env(self):
        """With a pool equal to num_tickers_per_episode, resampling changes nothing."""
        kwargs = dict(batch_size=2, tickers=POOL[:3], num_tickers_per_episode=3)
        fixed = create_env(SignalActionEnv, **kwargs)
        resampled = create_env(SignalActionEnv, resample_tickers=True, **kwargs)

        def policy(tensordict):
            return tensordict.set("action", torch.full((2, 3), 0.1))

        torch.testing.assert_close(resampled.rollout(5, policy), fixed.rollout(5, policy))
        assert list(resampled._tickers) == list(fixed._tickers) == POOL[:3]

    def test_benchmark_uses_drawn_tickers(self):
        """The reward benchmark is the mean price ratio over the drawn tickers only."""
        env = create_env(
            SignalActionEnv,
            batch_size=2,
            tickers=POOL,
            resample_tickers=True,
            num_tickers_per_episode=2,
        )
        env.set_seed(0)
        tensordict = env.reset()
        # No trade: the reward is the portfolio return minus the benchmark
        tensordict["action"] = torch.zeros(2, 2)
        out = env.step(tensordict)["next"]

        indices = env._ticker_indices
        price_0 = env.states_per_day[0]["adj_close"][indices]
        price_1 = env.states_per_day[1]["adj_close"][indices]
        torch.testing.assert_close(out["adj_close"], price_1.expand(2, 2))

        shares = tensordict["num_shares_owned"]
        value_0 = tensordict["cash"] + torch.sum(shares * price_0, dim=-1, keepdim=True)
        value_1 = tensordict["cash"] + torch.sum(shares * price_1, dim=-1, keepdim=True)
        benchmark = torch.mean(price_1 / price_0, dim=-1, keepdim=True)
        expected = torch.log(value_1 / value_0) - torch.log(benchmark)
        torch.testing.assert_close(out["reward"], expected)

    def test_eval_tickers_fixed(self):
        """Without resampling, every reset uses all configured tickers in order."""
        env = create_env(SignalActionEnv, batch_size=1, tickers=POOL, num_tickers_per_episode=2)
        check_env_specs(env)
        for _ in range(3):
            rollout = env.rollout(3)
            assert list(env._tickers) == POOL
            assert rollout["adj_close"].shape[-1] == len(POOL)
        df = env.process_rollout(rollout)
        assert [c for c in df.columns if c.startswith("close_")] == [f"close_{t}" for t in POOL]


if __name__ == "__main__":
    unittest.main()
