"""Module to evaluate an agent or algorithm."""

import contextlib
import math
import time
from collections.abc import Callable

import pandas as pd
import quantstats_lumi as qs
import torch
from tensordict import TensorDict
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor

from config.evaluation import EvaluationConfigSchema
from environment.base import BaseTradingEnv
from evaluation.metrics import compute_daily_returns, compute_turnover


def rollout(
    eval_env: EnvBase,
    policy: Callable | torch.nn.Module,
    config: EvaluationConfigSchema,
) -> TensorDict:
    """Rollout an environment according to a policy (actor or algorithm wrapper)."""
    # Check if the policy is an RL actor to apply RL-specific logic
    if isinstance(policy, ProbabilisticActor):
        policy.eval()
        exploration_context = set_exploration_type(
            ExplorationType.from_str(config.parameters.exploration_type)
        )
    else:
        # For non-RL policies (like our wrapper), create a null context
        exploration_context = contextlib.nullcontext()

    with (
        exploration_context,
        torch.no_grad(),
        torch.inference_mode(),
    ):
        eval_rollout = eval_env.rollout(
            max_steps=config.parameters.eval_rollout_steps,
            policy=policy,
            auto_cast_to_device=True,
            break_when_any_done=True,
        )

    if isinstance(policy, ProbabilisticActor):
        policy.train()

    return eval_rollout


def compute_rl_eval_metrics(eval_rollout: TensorDict) -> dict[str, float]:
    """Computes the RL related evaluation metrics and returns them."""
    episode_end = eval_rollout["next", "done"]
    episode_rewards = eval_rollout["next", "episode_reward"][episode_end]
    episode_rewards = episode_rewards.mean().item()
    episode_length = eval_rollout["next", "step_count"][episode_end]
    episode_length = episode_length.sum().item() / len(episode_length)

    metrics_to_log = {
        "eval/reward": episode_rewards,
        "eval/episode_length": episode_length,
        "eval/average_reward_per_step": episode_rewards / episode_length,
        # The metric to decide on: annualised log return in excess of equal weight
        "eval/excess_log_return_ann": episode_rewards / episode_length * 252,
    }
    return metrics_to_log


def compute_eval_metrics(df: pd.DataFrame) -> dict[str, float]:
    """Compute the portfolio metrics of an evaluation rollout.

    Sharpe ignores how much is invested (cash raises it), so decide on
    eval/excess_log_return_ann and read these alongside.
    """
    daily_returns = df["daily_returns"]
    metrics_to_log = {
        # Trading-day returns; quantstats defaults to 365 periods a year
        "eval/sharpe_ratio": qs.stats.sharpe(daily_returns, periods=252),
        "eval/max_drawdown": qs.stats.max_drawdown(daily_returns),
        "eval/turnover": compute_turnover(df),
    }

    return metrics_to_log


def evaluate(
    eval_env: BaseTradingEnv,
    policy: Callable | torch.nn.Module,
    config: EvaluationConfigSchema,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Roll out every fixed ticker subset of the env and average the metrics.

    Batch element b of the env trades its own subset, so an env with one element per
    subset covers them all in a single rollout.

    Args:
        eval_env (EnvBase): Environment to evaluate.
        policy (Callable | torch.nn.Module): Policy to evaluate (RL actor or wrapped algorithm).
        config (EvaluationConfigSchema): Evaluation configuration.

    Returns:
        tuple[Dict[str, float], pd.DataFrame]: Mean metrics over the subsets, plus the
            interquartile mean of the excess return, and the first subset's DataFrame.
    """
    eval_start = time.time()
    subset_metrics: list[dict[str, float]] = []
    eval_dfs: list[pd.DataFrame] = []
    num_subsets = eval_env.num_ticker_subsets
    num_elements = eval_env.batch_size.numel()
    for _ in range(math.ceil(num_subsets / num_elements)):
        eval_rollout = rollout(eval_env, policy, config)
        # Process now: the env's tickers change at the next reset
        for element in range(min(num_elements, num_subsets - len(eval_dfs))):
            eval_df = eval_env.process_rollout(eval_rollout, element)
            eval_df["daily_returns"] = compute_daily_returns(eval_df)
            subset_metrics.append(
                compute_rl_eval_metrics(eval_rollout[element]) | compute_eval_metrics(eval_df)
            )
            eval_dfs.append(eval_df)

    metrics = pd.DataFrame(subset_metrics)
    metrics_to_log = metrics.mean().to_dict()
    excess = metrics["eval/excess_log_return_ann"].sort_values()
    quarter = len(excess) // 4
    metrics_to_log["eval/excess_log_return_ann_iqm"] = excess.iloc[
        quarter : len(excess) - quarter
    ].mean()
    metrics_to_log["timer/eval/time"] = time.time() - eval_start

    return metrics_to_log, eval_dfs[0]
