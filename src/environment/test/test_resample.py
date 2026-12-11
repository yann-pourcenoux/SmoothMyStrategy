"""Tests for drawing the episode tickers from the pool at every reset."""

import unittest

import pandas as pd
import torch
from torchrl.envs.utils import check_env_specs

from environment.base import fixed_ticker_subsets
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
        """Without resampling, a pool no larger than num_tickers_per_episode is one
        subset: every reset uses all configured tickers in order."""
        env = create_env(SignalActionEnv, batch_size=1, tickers=POOL, num_tickers_per_episode=4)
        check_env_specs(env)
        for _ in range(3):
            rollout = env.rollout(3)
            assert list(env._tickers) == POOL
            assert rollout["adj_close"].shape[-1] == len(POOL)
        df = env.process_rollout(rollout)
        assert [c for c in df.columns if c.startswith("close_")] == [f"close_{t}" for t in POOL]


class TestEpisodeWindows(unittest.TestCase):
    """Test training episodes over windows of the period, with late-listed tickers."""

    # VVSM.DE is listed in December 2020, inside the 2020-2024 test period
    LATE_POOL = ["EUNK.DE", "SXR8.DE", "VVSM.DE"]

    def create_env(self, **kwargs):
        return create_env(
            SignalActionEnv,
            batch_size=2,
            tickers=self.LATE_POOL,
            resample_tickers=True,
            **{"num_tickers_per_episode": 2, "episode_length": 100, **kwargs},
        )

    def test_late_ticker_only_in_windows_with_prices(self):
        """VVSM.DE joins some episodes, never one starting before its prices."""
        env = self.create_env()
        check_env_specs(env)
        env.set_seed(0)
        first_price = pd.Timestamp("2020-12-11")
        episodes = set()
        for _ in range(10):
            rollout = env.rollout(1000, break_when_any_done=True)
            # Ends after episode_length steps, done only on the last one
            assert rollout.shape == (2, 100)
            assert (
                rollout["next", "done"][:, :-1].sum() == 0 and rollout["next", "done"][:, -1].all()
            )
            for key in ["adj_close", "action", ("next", "adj_close"), ("next", "reward")]:
                assert not rollout[key].isnan().any()
            df = env.process_rollout(rollout)
            assert df.index[0] == pd.Timestamp(env._dates[env._start_day])
            episodes.add((df.index[0], tuple(env._tickers)))
        late = [start for start, tickers in episodes if "VVSM.DE" in tickers]
        assert late and min(late) > first_price
        assert len({start for start, _ in episodes}) > 1

        # Same seed, same windows and tickers
        draws = []
        for _ in range(2):
            env.set_seed(0)
            env.reset()
            draws.append((env._start_day, tuple(env._tickers)))
        assert draws[0] == draws[1]

    def test_missing_prices_need_episode_length(self):
        """Without episode_length every ticker needs prices on every date."""
        with self.assertRaisesRegex(ValueError, r"every date: \['VVSM.DE'\]"):
            self.create_env(episode_length=None)
        with self.assertRaisesRegex(ValueError, "No window of 901 days has 3 tickers"):
            self.create_env(num_tickers_per_episode=3, episode_length=900)


class TestFixedTickerSubsets(unittest.TestCase):
    """Test the fixed ticker subsets used for evaluation."""

    def test_subsets_are_distinct_sorted_and_fixed(self):
        """Draws give distinct sorted subsets, the same on every call."""
        subsets = fixed_ticker_subsets(pool_size=20, size=5, count=16)
        assert subsets.shape == (16, 5)
        assert len({tuple(row.tolist()) for row in subsets}) == 16
        assert torch.equal(subsets, torch.sort(subsets, dim=-1).values)
        assert torch.equal(subsets, fixed_ticker_subsets(pool_size=20, size=5, count=16))

    def test_small_pool_gives_every_subset(self):
        """With fewer possible subsets than requested, every subset is used once."""
        assert fixed_ticker_subsets(pool_size=4, size=2, count=16).shape == (6, 2)
        assert fixed_ticker_subsets(pool_size=3, size=3, count=16).tolist() == [[0, 1, 2]]

    def test_resets_cycle_through_subsets(self):
        """Without resampling, each reset moves to the next fixed subset."""
        env = create_env(
            SignalActionEnv,
            batch_size=1,
            tickers=POOL,
            num_tickers_per_episode=2,
            num_ticker_subsets=3,
        )
        assert env.num_ticker_subsets == 3
        draws = []
        for _ in range(6):
            env.reset()
            draws.append(tuple(env._tickers))
        assert len(set(draws[:3])) == 3
        assert draws[3:] == draws[:3]


if __name__ == "__main__":
    unittest.main()
