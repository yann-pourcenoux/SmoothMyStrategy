"""Module to test the complete training, testing, and visualization pipeline."""

import os
import tempfile
import unittest

import hydra
import omegaconf
import torch

import evaluation.run_evaluation as run_evaluation
import rl.run_training as run_training
import visualization.visualize as visualize
from config.run import (
    QuantEvaluationRunConfigSchema,
    RLEvaluationRunConfigSchema,
    TrainingConfigRunSchema,
)


class TestPipeline(unittest.TestCase):
    """Tests for the training, testing, and visualization pipeline."""

    def test_rl_pipeline(self):
        """Test that the entire RL pipeline runs as expected."""
        with hydra.initialize(
            version_base=None,
            config_path="cfg",
            job_name="run_rl_pipeline_test",
        ):
            train_config = hydra.compose(config_name="rl_train")
        train_config: TrainingConfigRunSchema = omegaconf.OmegaConf.to_object(train_config)
        model = run_training.run_training(train_config)

        with hydra.initialize(
            version_base=None,
            config_path="cfg",
            job_name="run_rl_evaluation_test",
        ):
            eval_config = hydra.compose(config_name="rl_eval")
        eval_config: RLEvaluationRunConfigSchema = omegaconf.OmegaConf.to_object(eval_config)
        eval_df = run_evaluation.run_testing(eval_config, model)
        visualize.visualize(data=eval_df)

        # Evaluate from the saved model, which carries the observation statistics
        with tempfile.TemporaryDirectory() as directory:
            eval_config.policy.model_path = os.path.join(directory, "model.pth")
            torch.save(model, eval_config.policy.model_path)
            saved_eval_df = run_evaluation.run_testing(eval_config)
        self.assertEqual(len(saved_eval_df), len(eval_df))

    def test_same_seed_same_training(self):
        """Two trainings with the same seed end with identical weights."""
        with hydra.initialize(
            version_base=None,
            config_path="cfg",
            job_name="run_rl_seed_test",
        ):
            config = hydra.compose(
                config_name="rl_train", overrides=["training.parameters.num_epochs=1"]
            )

        def train_weights() -> list[torch.Tensor]:
            run_config: TrainingConfigRunSchema = omegaconf.OmegaConf.to_object(config)
            model = run_training.run_training(run_config)
            return [p.detach().clone() for p in model[:2].parameters()]

        for first, second in zip(train_weights(), train_weights(), strict=True):
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_quant_pipeline(self):
        """Test that the entire quant pipeline runs as expected."""
        with hydra.initialize(
            version_base=None,
            config_path="cfg",
            job_name="run_quant_pipeline_test",
        ):
            config = hydra.compose(config_name="quant_eval")
        config: QuantEvaluationRunConfigSchema = omegaconf.OmegaConf.to_object(config)
        eval_df = run_evaluation.run_testing(config)
        visualize.visualize(data=eval_df)


if __name__ == "__main__":
    unittest.main()
