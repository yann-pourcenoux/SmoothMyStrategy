"""Module to define the utilities for the investment environment."""

import hydra
from tensordict import TensorDictBase
from torch import Tensor
from torchrl.envs import Compose, DoubleToFloat, EnvBase, TransformedEnv
from torchrl.envs.transforms import (
    InitTracker,
    RewardSum,
    Stack,
    StepCounter,
    UnaryTransform,
    VecNormV2,
)

from config.environment import EnvironmentConfigSchema
from data.container import DataContainer
from environment.base import BaseTradingEnv


def create_env(
    env_class: str,
    data_container: DataContainer,
    seed: int | None,
    device: str,
    resample_tickers: bool = False,
    **config_kwargs,
) -> BaseTradingEnv:
    """Create a trading environment from config parameters.

    This function is designed to work with Hydra's instantiate() by accepting
    the environment configuration as keyword arguments.

    Args:
        env_class: Import path of the BaseTradingEnv subclass to build, e.g.
            "environment.signal_action.SignalActionEnv".
        data_container: DataContainer instance for the environment.
        seed: Random seed for the environment.
        device: Device to run the environment on.
        resample_tickers: Draw ``num_tickers_per_episode`` tickers from the pool at every
            reset (training). False uses every ticker in a fixed order (evaluation).
        **config_kwargs: Configuration parameters for EnvironmentConfigSchema.

    Returns:
        BaseTradingEnv: Configured environment instance.
    """
    config = EnvironmentConfigSchema(env_class=env_class, **config_kwargs)
    return hydra.utils.get_class(env_class)(
        config=config,
        data_container=data_container,
        seed=seed,
        device=device,
        resample_tickers=resample_tickers,
    )


class FeatureVecNorm(VecNormV2):
    """VecNormV2 with one statistic per feature, shared across ETFs and batch elements.

    Inputs have shape ``[..., num_tickers, num_features]``. Every dim but the last
    counts as a batch dim, so the statistics have shape ``[num_features]`` and fit any
    number of ETFs.
    """

    def __init__(self, in_keys):
        super().__init__(in_keys=in_keys, reduce_batch_dims=True)

    def _per_etf(self, data: TensorDictBase) -> TensorDictBase:
        data = data.select(*self.in_keys, strict=False)
        return data.auto_batch_size_(batch_dims=data.ndim + 1)

    def _maybe_stateful_init(self, data):
        super()._maybe_stateful_init(self._per_etf(data))

    def _stateful_update(self, data):
        super()._stateful_update(self._per_etf(data))


def cross_sectional_zscore(values: Tensor) -> Tensor:
    """Z-score ``[..., num_tickers]`` across the tickers; 0 when they are all equal."""
    centred = values - values.mean(-1, keepdim=True)
    return centred / values.std(-1, correction=0, keepdim=True).clamp_min(1e-8)


def _apply_transform_observation(env: BaseTradingEnv) -> TransformedEnv:
    """Build the per-ETF observation ``features``: ``[..., num_tickers, num_features]``.

    The portfolio ``weights`` (per-ETF shares then cash) stay unnormalised; the agent
    adds them to the features itself.
    """
    # xs_ features are compared across the episode's ETFs, which change every episode
    cross_sectional = [name for name in env.technical_indicators if name.startswith("xs_")]
    zscore = [UnaryTransform(cross_sectional, cross_sectional, fn=cross_sectional_zscore)]
    transformed_env = TransformedEnv(
        base_env=env,
        transform=Compose(
            *(zscore if cross_sectional else []),
            Stack(
                in_keys=env.technical_indicators,
                out_key="features",
                dim=-1,
                del_keys=False,
            ),
            FeatureVecNorm(in_keys=["features"]),
        ),
        device=env.device,
    )
    return transformed_env


def _apply_transforms(env: EnvBase) -> TransformedEnv:
    """Apply the transforms that training and evaluation rely on."""
    transformed_env = TransformedEnv(
        base_env=env,
        transform=Compose(
            InitTracker(),
            StepCounter(),
            DoubleToFloat(),
            RewardSum(),
        ),
        device=env.device,
    )
    return transformed_env


def apply_transforms(env: EnvBase) -> TransformedEnv:
    """Add the observation and bookkeeping transforms to a trading env."""
    env = _apply_transform_observation(env)
    env = _apply_transforms(env)
    return env


def get_observation_norm(env: EnvBase) -> VecNormV2:
    """Return the VecNormV2 transform that normalises the observation of ``env``."""
    while isinstance(env, TransformedEnv):
        for transform in env.transform:
            if isinstance(transform, VecNormV2):
                return transform
        env = env.base_env
    raise ValueError("The environment has no VecNormV2 transform.")


def load_observation_norm(env: EnvBase, source: VecNormV2) -> None:
    """Make ``env`` normalise observations with the frozen statistics of ``source``."""
    target = get_observation_norm(env)
    target.load_state_dict(source.frozen_copy().state_dict())
    target.freeze()
