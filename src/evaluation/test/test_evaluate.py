"""Tests for the evaluation over fixed ticker subsets."""

import math
import unittest

import numpy as np
import pandas as pd
import pytest
import torch

from config.evaluation import EvaluationConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms
from evaluation.evaluate import compute_eval_metrics, evaluate


class TestEvaluate(unittest.TestCase):
    """Test that evaluation covers every fixed subset once."""

    def test_one_rollout_per_subset(self):
        """Evaluate resets once per subset and reports finite mean metrics."""
        base_env = create_env(
            SignalActionEnv,
            batch_size=1,
            tickers=["EUNK.DE", "EXS1.DE", "IS3N.DE", "SXR8.DE"],
            num_tickers_per_episode=2,
            num_ticker_subsets=3,
        )
        resets = []
        original_reset = base_env._reset

        def counting_reset(tensordict=None):
            out = original_reset(tensordict)
            resets.append(tuple(base_env._tickers))
            return out

        base_env._reset = counting_reset
        env = apply_transforms(base_env)

        def hold(tensordict):
            return tensordict.set("action", torch.zeros(tensordict["weights"].shape[:-1] + (2,)))

        metrics, eval_df = evaluate(env, hold, EvaluationConfigSchema())

        assert len(resets) == 3 and len(set(resets)) == 3
        for key in ("eval/excess_log_return_ann", "eval/excess_log_return_ann_iqm"):
            assert math.isfinite(metrics[key])
        assert [c for c in eval_df.columns if c.startswith("close_")] == [
            f"close_{t}" for t in resets[0]
        ]


def test_batched_subsets_match_one_by_one():
    """An env with one batch element per subset gives the same metrics in one
    rollout."""

    def rebalance(tensordict):
        # Trade towards 40% per ETF, so the metrics depend on each subset's prices
        return tensordict.set("action", 0.4 - tensordict["weights"][..., :-1])

    metrics = {}
    for batch_size in (1, 3):
        env = apply_transforms(
            create_env(
                SignalActionEnv,
                batch_size=batch_size,
                tickers=["EUNK.DE", "EXS1.DE", "IS3N.DE", "SXR8.DE"],
                num_tickers_per_episode=2,
                num_ticker_subsets=3,
            )
        )
        metrics[batch_size], _ = evaluate(env, rebalance, EvaluationConfigSchema())
    for key, value in metrics[1].items():
        if not key.startswith("timer"):
            assert metrics[3][key] == pytest.approx(value, rel=1e-5), key


def test_sharpe_uses_trading_days():
    """Sharpe annualises daily returns with 252 trading days, not 365."""
    returns = pd.Series([0.01, -0.005, 0.002, 0.004, -0.001])
    df = pd.DataFrame(
        {"daily_returns": returns, "cash": 0.0, "close_A": 1.0, "num_shares_owned_A": 1.0}
    )
    expected = returns.mean() / returns.std() * np.sqrt(252)
    assert compute_eval_metrics(df)["eval/sharpe_ratio"] == pytest.approx(expected)


if __name__ == "__main__":
    unittest.main()
