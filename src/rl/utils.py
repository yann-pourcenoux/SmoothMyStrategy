"""Module that holds all the utils function to run the training."""

import time
from collections import defaultdict
from collections.abc import Callable

import torch
import tqdm
from tensordict import TensorDict
from torchrl.collectors import Collector
from torchrl.data import TensorDictPrioritizedReplayBuffer, TensorDictReplayBuffer
from torchrl.data.replay_buffers.storages import LazyMemmapStorage
from torchrl.envs import EnvBase
from torchrl.modules import ProbabilisticActor

from config.rl import CollectorConfigSchema, ReplayBufferConfigSchema


def make_collector(
    train_env: EnvBase,
    actor_model_explore: ProbabilisticActor,
    config: CollectorConfigSchema,
    device: str | torch.device = "cpu",
    seed: int = 0,
) -> Collector:
    """Make collector."""
    # Set actor to eval mode
    actor_model_explore.eval()

    collector = Collector(
        train_env,
        policy=actor_model_explore,
        frames_per_batch=config.frames_per_batch,
        total_frames=config.total_frames,
        storing_device=config.storage_device,
        env_device=device,
        policy_device=device,
    )
    collector.set_seed(seed)

    # Set actor back to train mode
    actor_model_explore.train()
    return collector


def make_replay_buffer(
    config: ReplayBufferConfigSchema, run_dir: str | None = None
) -> TensorDictPrioritizedReplayBuffer | TensorDictReplayBuffer:
    """Make replay buffer."""
    scratch_dir = run_dir if config.buffer_scratch_dir is None else config.buffer_scratch_dir
    storage = LazyMemmapStorage(
        config.buffer_size,
        scratch_dir=scratch_dir,
        device="cpu",
    )
    if config.prb:
        replay_buffer = TensorDictPrioritizedReplayBuffer(
            alpha=config.alpha,
            beta=config.beta,
            pin_memory=config.pin_memory,
            prefetch=config.prefetch,
            storage=storage,
            batch_size=config.batch_size,
        )
    else:
        replay_buffer = TensorDictReplayBuffer(
            pin_memory=config.pin_memory,
            prefetch=config.prefetch,
            storage=storage,
            batch_size=config.batch_size,
        )
    return replay_buffer


def compute_portfolio_value(tensordict: TensorDict) -> list[float] | list[list[float]]:
    """Compute the value of a portfolio over the time steps and batch dimensions."""
    portfolio_value = tensordict["cash"] + torch.sum(
        tensordict["num_shares_owned"] * tensordict["adj_close"],
        dim=-1,
        keepdim=True,
    )
    portfolio_value = portfolio_value.squeeze(-1)
    if len(portfolio_value.shape) == 2:
        portfolio_value = portfolio_value.mean(dim=0)
    return portfolio_value.tolist()


def get_device(device: str | None) -> torch.device:
    """Get the device."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def collect_data(
    collector: Collector,
    replay_buffer: TensorDictPrioritizedReplayBuffer | TensorDictReplayBuffer,
    num_steps_per_episode: int,
    advantage_module: Callable | None = None,
) -> dict[str, float]:
    # Set the policy in eval mode
    collector.policy.eval()

    metrics_history: defaultdict[str, list[float]] = defaultdict(list)
    sampling_start = time.time()
    for i, tensordict in tqdm.tqdm(
        enumerate(collector),
        total=num_steps_per_episode,
        desc="Sampling",
        unit="step",
        leave=False,
    ):
        # Stop the loop if reached the number of steps
        if i == num_steps_per_episode:
            break

        # Update weights of the inference policy
        collector.update_policy_weights_()

        # Compute the advantage
        if advantage_module:
            with torch.no_grad():
                tensordict = advantage_module(tensordict)

        # Add to replay buffer
        tensordict = tensordict.reshape(-1)
        replay_buffer.extend(tensordict.cpu())

        # Add metrics
        episode_end = tensordict["next", "done"]
        episode_rewards = tensordict["next", "episode_reward"][episode_end]
        # Logging
        if len(episode_rewards) > 0:
            episode_length = tensordict["next", "step_count"][episode_end]
            episode_length = episode_length.sum().item() / len(episode_length)
            metrics_history["train/episode_length"].append(episode_length)

            episode_rewards = episode_rewards.mean().item()
            metrics_history["train/reward"].append(episode_rewards)

            # This is conceptually wrong but ok in practice since all the trajectories
            # have the same length
            average_reward_per_step = episode_rewards / episode_length
            metrics_history["train/average_reward_per_step"].append(average_reward_per_step)

    sampling_time = time.time() - sampling_start
    metrics_to_log = {k: sum(v) / len(v) for k, v in metrics_history.items()}
    metrics_to_log["timer/train/sampling_time"] = sampling_time

    # Set the policy back to train mode
    collector.policy.train()
    return metrics_to_log
