"""Module to run a training."""

import json
import math
import os
from typing import Any, cast

import hydra
import loguru
import numpy as np
import omegaconf
import torch
import tqdm
import wandb

import data.container
import data.preprocessing
import evaluation.evaluate as evaluate
import logger as logger
import rl.agents as agents
import rl.losses as losses
import rl.optimizers as optimizers
import rl.train as train
import rl.utils as utils
from config.run import TrainingConfigRunSchema
from environment.utils import apply_transforms, get_observation_norm, load_observation_norm
from quant.baselines import evaluate_baselines


@hydra.main(version_base=None, config_path="../cfg", config_name="train_multi_etf")
def main(cfg: omegaconf.DictConfig):
    """Wrapper to start the training and interact with hydra."""
    config = cast(TrainingConfigRunSchema, omegaconf.OmegaConf.to_object(cfg))
    loguru.logger.info(
        "Running training with the config...\n" + omegaconf.OmegaConf.to_yaml(config)
    )
    return run_training(config)


def run_training(config: TrainingConfigRunSchema):
    """Train an agent."""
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
        tags=["training"],
    )

    # Get environments
    train_data_container = data.container.DataContainer(
        loading_config=config.training.loading,
        preprocessing_config=config.training.preprocessing,
    )
    eval_data_container = data.container.DataContainer(
        loading_config=config.evaluation.loading,
        preprocessing_config=config.evaluation.preprocessing,
    )

    # Create environments
    train_env = apply_transforms(
        env=hydra.utils.instantiate(
            config.training.environment,
            data_container=train_data_container,
            seed=config.run_parameters.seed,
            device=device,
            resample_tickers=True,
        ),
    )
    eval_env = apply_transforms(
        env=hydra.utils.instantiate(
            config.evaluation.environment,
            data_container=eval_data_container,
            seed=config.run_parameters.seed,
            device=device,
        ),
    )
    # Baselines on the same eval split, to read the RL metrics against
    run.summary.update(evaluate_baselines(config.evaluation, config.run_parameters.seed, device))

    # Create agent
    model, exploration_policy = agents.make_sac_agent(
        train_env=train_env,
        eval_env=eval_env,
        config=config.agent,
        device=device,
    )

    # Create SAC loss
    loss_module, target_net_updater = losses.make_loss_module(
        model=model,
        config=config.training.loss,
    )

    # Create off-policy collector
    collector = utils.make_collector(
        train_env=train_env,
        actor_model_explore=exploration_policy,
        config=config.training.collector,
        device=device,
        seed=config.run_parameters.seed,
    )

    # Create replay buffer
    replay_buffer = utils.make_replay_buffer(config=config.training.replay_buffer, run_dir=run.dir)

    # Create optimizers
    model_optimizers = optimizers.make_sac_optimizer(
        loss_module=loss_module,
        config=config.training.optimizer,
    )

    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.training.optimizer.T_max,
            eta_min=config.training.optimizer.eta_min,
        )
        for optimizer in model_optimizers
    ]

    # Compile
    torch.compile(exploration_policy)
    torch.compile(model)
    torch.compile(loss_module)

    # Main loop
    for epoch in tqdm.tqdm(
        range(config.training.parameters.num_epochs),
        unit="epoch",
        leave=True,
        desc="Training status",
    ):
        metrics_to_log: dict[str, Any] = {"train/learning_rate": schedulers[0].get_last_lr()}
        # Collect data
        metrics_to_log.update(
            utils.collect_data(
                collector,
                replay_buffer,
                num_steps_per_episode=math.ceil(
                    (config.training.environment.episode_length or collector.env._num_time_steps)
                    * (config.training.environment.batch_size or 1)
                    / config.training.collector.frames_per_batch
                ),
            )
        )

        # Update the models
        metrics_to_log.update(
            train.train(
                config.training,
                replay_buffer,
                collector,
                loss_module,
                model_optimizers,
                target_net_updater,
                schedulers,
            )
        )

        # Evaluation, with the training observation statistics frozen
        load_observation_norm(eval_env, get_observation_norm(train_env))
        metrics_to_log.update(
            evaluate.evaluate(
                eval_env,
                exploration_policy,
                config.evaluation,
            )[0]
        )

        # Log the metrics, also to a local file that compare_configs reads
        wandb.log(metrics_to_log, step=epoch)
        with open(os.path.join(run.dir, "metrics.jsonl"), "a") as file:
            file.write(json.dumps({"epoch": epoch, **metrics_to_log}, default=float) + "\n")

    collector.shutdown()

    # Save the observation statistics with the model so evaluation can reuse them
    model.append(get_observation_norm(train_env).frozen_copy())
    logger.log_model(model)

    wandb.finish()

    return model


if __name__ == "__main__":
    main()
