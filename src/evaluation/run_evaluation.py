"""Module to run a testing."""

from typing import cast

import hydra
import loguru
import numpy as np
import omegaconf
import pandas as pd
import torch
import wandb
from omegaconf import DictConfig
from torchrl.envs import EnvBase, TransformedEnv
from torchrl.envs.transforms import VecNormV2
from torchrl.modules import ProbabilisticActor

import data.container
import data.preprocessing
import evaluation.analysis as analysis
import evaluation.evaluate as evaluate
import logger as logger
import rl.utils as utils
from config.base import BasePolicyConfigSchema
from config.quant import QuantPolicyConfigSchema
from config.rl import RLPolicyConfigSchema
from config.run import EvaluationRunConfigSchema
from environment.utils import apply_transforms, load_observation_norm
from quant.baselines import evaluate_baselines
from quant.buy_random_distribution import BuyRandomDistributionPolicy


@hydra.main(version_base=None, config_path="../cfg", config_name="evaluation")
def main(cfg: DictConfig):
    """Wrapper to start the testing and interact with hydra."""
    config = cast(EvaluationRunConfigSchema, omegaconf.OmegaConf.to_object(cfg))
    loguru.logger.info(
        "Running training with the config...\n" + omegaconf.OmegaConf.to_yaml(config)
    )
    return run_testing(config)


def load_policy(policy_config: BasePolicyConfigSchema):
    # Handle quant models (RL models are loaded in run_testing)
    if isinstance(policy_config, QuantPolicyConfigSchema):
        # Create the quant algorithm based on configuration
        if policy_config.algorithm_name == "BuyRandomDistribution":
            return BuyRandomDistributionPolicy()
        else:
            # Add more algorithm types here as needed
            raise ValueError(f"Unknown quant algorithm: {policy_config.algorithm_name}")
    else:
        raise ValueError("Unknown config type.")


def make_eval_env(config: EvaluationRunConfigSchema, device) -> TransformedEnv:
    """Build the evaluation environment of ``config``."""
    data_container = data.container.DataContainer(
        loading_config=config.evaluation.loading,
        preprocessing_config=config.evaluation.preprocessing,
    )
    return apply_transforms(
        env=hydra.utils.instantiate(
            config.evaluation.environment,
            data_container=data_container,
            seed=config.run_parameters.seed,
            device=device,
        ),
    )


def load_actor(eval_env: EnvBase, model: torch.nn.ModuleList) -> ProbabilisticActor:
    """Return the actor of a trained ``model``, and make ``eval_env`` normalise
    observations with the statistics saved at the end of training."""
    observation_norm = next((m for m in model if isinstance(m, VecNormV2)), None)
    if observation_norm is None:
        raise ValueError("The model has no saved observation statistics, retrain it.")
    load_observation_norm(eval_env, observation_norm)
    return model[0]


def run_testing(
    config: EvaluationRunConfigSchema, model: torch.nn.ModuleList | None = None
) -> pd.DataFrame:
    # Find device
    device = utils.get_device(config.run_parameters.device)

    # Set seed
    torch.manual_seed(config.run_parameters.seed)
    np.random.seed(config.run_parameters.seed)

    # Initialize wandb
    run = wandb.init(
        project=config.logging.project,
        name=config.logging.experiment,
        config=vars(config),
        dir=config.logging.logging_directory,
        mode="offline" if not config.logging.online else "online",
        tags=["testing"],
    )

    eval_env = make_eval_env(config, device)

    if model is None and isinstance(config.policy, RLPolicyConfigSchema):
        model = torch.load(config.policy.model_path, weights_only=False)

    if model is None:
        exploration_policy = load_policy(config.policy)
    else:
        exploration_policy = load_actor(eval_env, model)

    # Compute metrics
    metrics_to_log, eval_df = evaluate.evaluate(
        eval_env,
        exploration_policy,
        config.evaluation,
    )

    logger.log_df(eval_df, "eval_df")

    analysis.log_report(eval_df["daily_returns"], output_path=run.dir)

    # Log the metrics, with the baselines on the same split to read them against
    wandb.log(metrics_to_log)
    run.summary.update(evaluate_baselines(config.evaluation, config.run_parameters.seed, device))

    wandb.finish()
    return eval_df


if __name__ == "__main__":
    main()
