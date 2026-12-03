"""Tests for the evaluation over fixed ticker subsets."""

import math
import unittest

import torch

from config.evaluation import EvaluationConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms
from evaluation.evaluate import evaluate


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


if __name__ == "__main__":
    unittest.main()
