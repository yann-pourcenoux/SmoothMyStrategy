"""Tests for the train/eval split validation of the training run config."""

import unittest

import hydra
import omegaconf


def load_training_config(overrides: list[str]) -> object:
    """Compose the test training config with overrides and build the schema."""
    with hydra.initialize(version_base=None, config_path="cfg", job_name="split_test"):
        config = hydra.compose(config_name="rl_train", overrides=overrides)
    return omegaconf.OmegaConf.to_object(config)


class TestTrainEvalSplit(unittest.TestCase):
    """Tests for the train/eval split validation."""

    def test_shipped_config_loads(self):
        load_training_config([])

    def test_eval_ticker_in_training_pool(self):
        with self.assertRaisesRegex(Exception, r"training pool: \['SXR8.DE'\]"):
            load_training_config(["evaluation.loading.tickers=[SXR8.DE,EXS1.DE]"])

    def test_eval_dates_overlap_training(self):
        with self.assertRaisesRegex(Exception, "2023-06-01 is before training end date"):
            load_training_config(["evaluation.environment.start_date=2023-06-01"])

    def test_pool_smaller_than_episode(self):
        with self.assertRaisesRegex(Exception, "fewer than num_tickers_per_episode=3"):
            load_training_config(["training.environment.num_tickers_per_episode=3"])


if __name__ == "__main__":
    unittest.main()
