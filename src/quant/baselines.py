"""Rule-based baselines, evaluated on the same env, subsets and costs as RL runs.

Each baseline sets target portfolio weights for the flexible env (SignalActionEnv): the
action is target weight minus current weight, a fraction of portfolio value.
"""

import dataclasses
import fcntl
import glob
import hashlib
import json
import os

import hydra
import torch
from tensordict import TensorDict
from torch import nn

from config.evaluation import EvaluationConfigSchema
from data.constants import _repository_path
from data.container import DataContainer
from data.download import manifest_path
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
# Delete this folder to force the baselines to be recomputed
CACHE_DIR = os.path.join(_repository_path, "outputs", "baselines")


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

    The result is cached in CACHE_DIR, keyed by the evaluation config, the price store's
    manifest and the source code, so the seeds of a comparison compute it once.

    Returns:
        Metrics keyed ``baseline/<name>/<metric>``, e.g.
        ``baseline/equal_weight_monthly/excess_log_return_ann``. Empty for envs other
        than the flexible SignalActionEnv, whose actions the baselines produce.
    """
    if not config.environment.env_class.endswith(".SignalActionEnv"):
        return {}
    key = hashlib.sha256()
    key.update(json.dumps(dataclasses.asdict(config), sort_keys=True, default=str).encode())
    # The seed only matters through a random initial distribution
    random_start = config.environment.random_initial_distribution is not None
    key.update(str(seed if random_start else None).encode())
    with open(manifest_path(config.loading.universe), "rb") as file:
        key.update(file.read())
    src = os.path.join(_repository_path, "src")
    for path in sorted(glob.glob(f"{src}/**/*.py", recursive=True)):
        with open(path, "rb") as file:
            key.update(file.read())
    path = os.path.join(CACHE_DIR, f"{key.hexdigest()}.json")
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(f"{path}.lock", "w") as lock:
        # Runs started together wait for the first one instead of all computing
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(path):
            metrics = _compute_baselines(config, seed, device)
            with open(path, "w") as file:
                json.dump(metrics, file)
        with open(path) as file:
            return json.load(file)


def _compute_baselines(
    config: EvaluationConfigSchema, seed: int, device: str | torch.device
) -> dict[str, float]:
    """Evaluate every baseline on the evaluation split, without the cache."""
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
                metrics[f"baseline/{name}/{key.removeprefix('eval/')}"] = float(value)
    return metrics
