"""Tests for the attribution diagnostics."""

import unittest

import pandas as pd
import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictModule
from torch import Tensor, nn
from torchrl.modules import ProbabilisticActor
from torchrl.modules.distributions import TanhNormal

from config.evaluation import EvaluationConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, get_observation_norm
from evaluation.attribution import attribution, integrated_gradients

INDICATORS = ("log_return_1", "log_return_2", "log_return_3")


class FirstFeature(nn.Module):
    """Action means that depend on the first feature only."""

    def forward(self, features: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
        return 3 * features[..., 0], torch.ones_like(features[..., 0])


def first_feature_actor() -> ProbabilisticActor:
    return ProbabilisticActor(
        TensorDictModule(
            FirstFeature(), in_keys=["features", "weights"], out_keys=["loc", "scale"]
        ),
        in_keys=["loc", "scale"],
        distribution_class=TanhNormal,
        distribution_kwargs={"low": -1.0, "high": 1.0, "tanh_loc": False},
    )


class TestAttribution(unittest.TestCase):
    """Both methods find the only feature the actor uses."""

    def test_integrated_gradients_of_linear_actor(self):
        """For loc = 3 * x0, the integrated gradients are exactly 3 * x0."""
        features = torch.randn(5, 4, 3)
        states = TensorDict(features=features, weights=torch.rand(5, 5), batch_size=[5])
        expected = torch.tensor([3 * features[..., 0].abs().mean().item(), 0.0, 0.0])
        torch.testing.assert_close(integrated_gradients(first_feature_actor(), states), expected)

    def test_ranks_the_used_feature_first(self):
        """Only the first feature moves the actions and the return; same seed, same
        table."""
        env = apply_transforms(
            create_env(
                SignalActionEnv,
                batch_size=1,
                tickers=["EUNK.DE", "EXS1.DE", "IS3N.DE", "SXR8.DE"],
                technical_indicators=INDICATORS,
                end_date="2020-07-01",
            )
        )
        # Frozen statistics, as for a saved model, so every rollout sees the same inputs
        env.rollout(10)
        get_observation_norm(env).freeze()
        actor, config = first_feature_actor(), EvaluationConfigSchema()

        table = attribution(env, actor, config, seed=0)

        assert list(table.index) == list(INDICATORS)
        assert (table.iloc[0] != 0).all()
        assert (table.iloc[1:] == 0).all().all()
        pd.testing.assert_frame_equal(attribution(env, actor, config, seed=0), table)


if __name__ == "__main__":
    unittest.main()
