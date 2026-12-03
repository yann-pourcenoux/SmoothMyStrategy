"""Rule-based baselines, evaluated on the same env, subsets and costs as RL runs.

Each baseline sets target portfolio weights for the flexible env (SignalActionEnv): the
action is target weight minus current weight, a fraction of portfolio value.
"""

import dataclasses

import hydra
import torch
from tensordict import TensorDict
from torch import nn

from config.evaluation import EvaluationConfigSchema
from data.container import DataContainer
from environment.utils import apply_transforms
from evaluation.evaluate import evaluate

# Raw features the baselines read; computed on the full price history
BASELINE_FEATURES = ["log_return_21", "log_return_252", "volatility_63"]
BASELINES = [
    "cash",
    "buy_and_hold",
    "equal_weight_daily",
    "equal_weight_monthly",
    "inverse_vol_monthly",
    "trend_monthly",
    "momentum_top3_monthly",
]


class TargetWeightBaseline(nn.Module):
    """Trade to the baseline's target weights; monthly baselines trade on the first
    trading day of the month only.

    - cash: sell everything.
    - buy_and_hold: never trade (the env starts in equal weight).
    - equal_weight_daily / equal_weight_monthly: 1/N per ETF.
    - inverse_vol_monthly: weights proportional to 1 / 63-day volatility.
    - trend_monthly: 1/N per ETF whose 12-1 month return is positive, else cash.
    - momentum_top3_monthly: equal weight in the 3 ETFs with the best 12-1 month return.
    """

    def __init__(self, name: str):
        super().__init__()
        if name not in BASELINES:
            raise ValueError(f"Unknown baseline {name!r}, expected one of {BASELINES}")
        self.name = name

    def _target(self, tensordict: TensorDict, weights: torch.Tensor) -> torch.Tensor:
        num_tickers = weights.shape[-1]
        # 12-1 momentum: log return from 252 to 21 trading days ago
        momentum = tensordict["log_return_252"] - tensordict["log_return_21"]
        if self.name == "cash":
            return torch.zeros_like(weights)
        if self.name == "buy_and_hold":
            return weights
        if self.name.startswith("equal_weight"):
            return torch.full_like(weights, 1 / num_tickers)
        if self.name == "inverse_vol_monthly":
            inverse_vol = 1 / tensordict["volatility_63"]
            return inverse_vol / inverse_vol.sum(-1, keepdim=True)
        if self.name == "trend_monthly":
            return (momentum > 0).float() / num_tickers
        top = torch.topk(momentum, k=min(3, num_tickers), dim=-1).indices
        target = torch.zeros_like(weights).scatter_(-1, top, 1.0)
        return target / target.sum(-1, keepdim=True)

    def forward(self, tensordict: TensorDict) -> TensorDict:
        weights = tensordict["weights"][..., :-1]
        action = self._target(tensordict, weights) - weights
        if self.name.endswith("_monthly"):
            first_day = tensordict["is_first_day_of_month"][..., :1]
            action = torch.where(first_day, action, torch.zeros_like(action))
        return tensordict.set("action", action.clamp(-1, 1))


def evaluate_baselines(
    config: EvaluationConfigSchema, seed: int, device: str | torch.device
) -> dict[str, float]:
    """Evaluate every baseline on the evaluation split.

    Returns:
        Metrics keyed ``baseline/<name>/<metric>``, e.g.
        ``baseline/equal_weight_monthly/excess_log_return_ann``. Empty for envs other
        than the flexible SignalActionEnv, whose actions the baselines produce.
    """
    if not config.environment.env_class.endswith(".SignalActionEnv"):
        return {}
    preprocessing = dataclasses.replace(
        config.preprocessing, technical_indicators=BASELINE_FEATURES
    )
    env = apply_transforms(
        hydra.utils.instantiate(
            config.environment,
            data_container=DataContainer(config.loading, preprocessing),
            seed=seed,
            device=device,
        )
    )
    metrics = {}
    for name in BASELINES:
        baseline_metrics, _ = evaluate(env, TargetWeightBaseline(name), config)
        for key, value in baseline_metrics.items():
            if key.startswith("eval/"):
                metrics[f"baseline/{name}/{key.removeprefix('eval/')}"] = value
    return metrics
