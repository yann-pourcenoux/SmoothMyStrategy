"""Tests that evaluation normalises observations with the training statistics."""

import os
import tempfile
import unittest

import torch
from torch import nn

from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, get_observation_norm, load_observation_norm

TICKERS = ["SXR8.DE", "EUNK.DE"]


def _make_env():
    return apply_transforms(create_env(SignalActionEnv, batch_size=2, tickers=TICKERS))


class TestObservationNorm(unittest.TestCase):
    """The eval env must reuse the frozen training VecNormV2 statistics."""

    def setUp(self):
        torch.manual_seed(0)
        self.train_env = _make_env()
        self.train_env.rollout(30)
        self.train_norm = get_observation_norm(self.train_env)

    def _assert_same_normalisation(self, eval_env):
        # Both envs start on the same day, so their raw features are identical
        self.train_norm.freeze()
        expected = self.train_env.reset()["features"]
        self.train_norm.unfreeze()
        torch.testing.assert_close(eval_env.reset()["features"], expected)

    def test_eval_env_uses_training_statistics(self):
        """Eval env normalises like the training env and does not update the stats."""
        eval_env = _make_env()
        load_observation_norm(eval_env, self.train_norm)
        self._assert_same_normalisation(eval_env)

        # Frozen: running the eval env leaves its statistics unchanged
        eval_env.rollout(10)
        self._assert_same_normalisation(eval_env)

    def test_saved_statistics_are_reused(self):
        """Statistics saved with the model are loaded back into a fresh eval env."""
        model = nn.ModuleList([nn.Linear(1, 1), self.train_norm.frozen_copy()])
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pth")
            torch.save(model, path)
            loaded = torch.load(path, weights_only=False)

        eval_env = _make_env()
        load_observation_norm(eval_env, loaded[-1])
        self._assert_same_normalisation(eval_env)


if __name__ == "__main__":
    unittest.main()
