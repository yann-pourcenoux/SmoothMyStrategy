"""Tests for the train/eval split validation of the training run config."""

import unittest

import hydra
import omegaconf

import config.run  # noqa: F401  # registers the structured configs
from data.pools import EPISODE_LENGTH

TEST_PERIOD = [
    "evaluation.environment.start_date=2022-06-01",
    "evaluation.environment.end_date=2023-01-01",
]


def load_training_config(
    overrides: list[str], config_name: str = "rl_train", config_path: str = "cfg"
) -> object:
    """Compose a test config with overrides and build the schema."""
    with hydra.initialize(version_base=None, config_path=config_path, job_name="split_test"):
        config = hydra.compose(config_name=config_name, overrides=overrides)
    return omegaconf.OmegaConf.to_object(config)


class TestTrainEvalSplit(unittest.TestCase):
    """Tests for the train/eval split validation."""

    def test_shipped_config_loads(self):
        load_training_config([])

    def test_default_experiment_loads(self):
        config = load_training_config([], "train_multi_etf", "../cfg")
        self.assertEqual(len(config.training.loading.tickers), 45)
        self.assertEqual(len(config.evaluation.loading.tickers), 22)
        self.assertEqual(config.training.environment.episode_length, EPISODE_LENGTH)

    def test_eval_ticker_in_training_pool(self):
        with self.assertRaisesRegex(Exception, r"training pool: \['SXR8.DE'\]"):
            load_training_config(["evaluation.loading.tickers=[SXR8.DE,EXS1.DE]"])

    def test_training_outside_train_split(self):
        with self.assertRaisesRegex(Exception, "Training period .* outside the train split"):
            load_training_config(["training.environment.end_date=2018-09-01"])

    def test_eval_in_test_split_needs_final_test(self):
        with self.assertRaisesRegex(Exception, "outside the validation split"):
            load_training_config(TEST_PERIOD)

    def test_eval_in_test_split_with_final_test(self):
        load_training_config(TEST_PERIOD + ["run_parameters.final_test=true"])

    def test_final_test_rejects_validation_period(self):
        with self.assertRaisesRegex(Exception, "outside the test split"):
            load_training_config(["run_parameters.final_test=true"])

    def test_standalone_eval_in_test_split_needs_final_test(self):
        load_training_config([], "rl_eval")
        with self.assertRaisesRegex(Exception, "outside the validation split"):
            load_training_config(TEST_PERIOD, "rl_eval")
        load_training_config(TEST_PERIOD + ["run_parameters.final_test=true"], "rl_eval")

    def test_eval_ticker_in_training_cluster(self):
        with self.assertRaisesRegex(Exception, r"\{0: \(\['SXR8.DE'\], \['EUNL.DE'\]\)\}"):
            load_training_config(["evaluation.loading.tickers=[EUNL.DE,EXS1.DE]"])

    def test_pool_smaller_than_episode(self):
        with self.assertRaisesRegex(Exception, "fewer than num_tickers_per_episode=3"):
            load_training_config(["training.environment.num_tickers_per_episode=3"])


if __name__ == "__main__":
    unittest.main()
