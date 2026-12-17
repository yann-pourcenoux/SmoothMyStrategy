"""Tests for the cross-sectional (xs_) features."""

import torch

from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, cross_sectional_zscore

TICKERS = ["SXR8.DE", "EUNK.DE", "IS3N.DE"]


def test_zscore():
    """Each row has mean 0 and std 1 across tickers; equal tickers give 0."""
    values = torch.tensor([[1.0, 2.0, 6.0], [3.0, 3.0, 3.0]])
    z = cross_sectional_zscore(values)
    torch.testing.assert_close(z.mean(-1), torch.zeros(2))
    torch.testing.assert_close(z[0].std(correction=0), torch.tensor(1.0))
    assert torch.equal(z[1], torch.zeros(3))
    assert torch.equal(cross_sectional_zscore(torch.tensor([[5.0]])), torch.zeros(1, 1))


def test_xs_feature_is_zscore_of_its_base():
    """xs_log_return_5 is log_return_5 z-scored across the episode's ETFs."""

    def rollout(feature):
        env = create_env(
            SignalActionEnv, batch_size=2, tickers=TICKERS, technical_indicators=(feature,)
        )
        return apply_transforms(env).rollout(5)

    raw, xs = rollout("log_return_5"), rollout("xs_log_return_5")
    torch.testing.assert_close(xs["xs_log_return_5"], cross_sectional_zscore(raw["log_return_5"]))
    # The agent's features are the z-scores, normalised by FeatureVecNorm
    assert xs["features"].shape == raw["features"].shape
