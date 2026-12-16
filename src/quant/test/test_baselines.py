"""Tests for the rule-based baselines."""

import math

import pytest
import torch
from tensordict import TensorDict

import quant.baselines
from config.data import DataLoaderConfigSchema, DataPreprocessingConfigSchema
from config.environment import EnvironmentConfigSchema
from config.evaluation import EvaluationConfigSchema
from quant.baselines import BASELINES, TargetWeightBaseline, evaluate_baselines


def _state(first_day: bool) -> TensorDict:
    """One batch element, 4 ETFs held in equal weight, no cash."""
    return TensorDict(
        {
            "weights": torch.tensor([[0.25, 0.25, 0.25, 0.25, 0.0]]),
            "is_first_day_of_month": torch.full((1, 4), first_day),
            # 12-1 momentum (log_return_252 - log_return_21): +0.3, -0.1, +0.2, +0.1
            "log_return_252": torch.tensor([[0.3, -0.1, 0.25, 0.1]]),
            "log_return_21": torch.tensor([[0.0, 0.0, 0.05, 0.0]]),
            "volatility_63": torch.tensor([[0.01, 0.02, 0.01, 0.02]]),
        },
        batch_size=[1],
    )


@pytest.mark.parametrize(
    "name, expected_target",
    [
        ("cash", [0.0, 0.0, 0.0, 0.0]),
        ("buy_and_hold", [0.25, 0.25, 0.25, 0.25]),
        ("equal_weight_daily", [0.25, 0.25, 0.25, 0.25]),
        ("inverse_vol_monthly", [1 / 3, 1 / 6, 1 / 3, 1 / 6]),
        ("trend_monthly", [0.25, 0.0, 0.25, 0.25]),
        ("momentum_top3_monthly", [1 / 3, 0.0, 1 / 3, 1 / 3]),
    ],
)
def test_targets(name: str, expected_target: list[float]) -> None:
    """The action moves the current weights to the baseline's target weights."""
    action = TargetWeightBaseline(name)(_state(first_day=True))["action"]
    torch.testing.assert_close(action + 0.25, torch.tensor([expected_target]))


def test_monthly_baselines_hold_between_rebalances() -> None:
    """Monthly baselines only trade on the first trading day of the month."""
    for name in BASELINES:
        action = TargetWeightBaseline(name)(_state(first_day=False))["action"]
        if name.endswith("_monthly"):
            assert torch.all(action == 0), name


def test_unknown_baseline() -> None:
    with pytest.raises(ValueError, match="Unknown baseline"):
        TargetWeightBaseline("magic")


def test_evaluate_baselines(tmp_path, monkeypatch) -> None:
    """Every baseline runs on the eval split; daily equal weight is the benchmark."""
    monkeypatch.setattr(quant.baselines, "CACHE_DIR", str(tmp_path))
    start, end = "2023-01-01", "2023-06-01"
    config = EvaluationConfigSchema(
        loading=DataLoaderConfigSchema(tickers=["EUNK.DE", "SXR8.DE"]),
        preprocessing=DataPreprocessingConfigSchema(
            technical_indicators=["log_return_1"], start_date=start, end_date=end
        ),
        environment=EnvironmentConfigSchema(
            cash=1000.0,
            num_tickers_per_episode=2,
            start_date=start,
            end_date=end,
        ),
    )
    metrics = evaluate_baselines(config, seed=0, device="cpu")
    for name in BASELINES:
        assert math.isfinite(metrics[f"baseline/{name}/excess_log_return_ann"]), name
    # Rebalancing daily to equal weight without costs is the reward benchmark
    assert abs(metrics["baseline/equal_weight_daily/excess_log_return_ann"]) < 1e-4

    # Another seed reads the same result from the cache, without recomputing it
    def fail(*args):
        raise AssertionError("baselines recomputed")

    monkeypatch.setattr(quant.baselines, "_compute_baselines", fail)
    assert evaluate_baselines(config, seed=1, device="cpu") == metrics
