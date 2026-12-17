"""Module to hold the config for the RL."""

from dataclasses import field

import pydantic

from config.base import (
    BaseAgentConfigSchema,
    BasePolicyConfigSchema,
    BaseTrainingConfigSchema,
)


@pydantic.dataclasses.dataclass
class RLAgentConfigSchema(BaseAgentConfigSchema):
    """Configuration schema for neural network-based agents."""

    hidden_sizes: tuple[int, ...] = field(default_factory=lambda: (256, 256))
    default_policy_scale: float = 1.0
    scale_lb: float = 0.1
    activation: str = "relu"
    layer_norm: bool = False
    # Mixer across ETFs: "mean_pool" (actor only) or "attention" (actor and critic)
    mixer: str = "mean_pool"
    model_path: str | None = None


@pydantic.dataclasses.dataclass
class LossConfigSchema:
    """Configuration schema for the loss."""

    loss_function: str = "l2"
    # Q-networks in the ensemble; the target takes their minimum
    num_qvalue_nets: int = 2
    alpha_init: float = 0.05
    # Keep the entropy weight at alpha_init: a learned alpha collapsed towards 0 (#49)
    fixed_alpha: bool = True
    gamma: float = 0.99
    target_update_polyak: float = 0.995


@pydantic.dataclasses.dataclass
class ReplayBufferConfigSchema:
    """Configuration schema for the replay buffer."""

    batch_size: int = 512
    prb: bool = False
    alpha: float = 0.7
    beta: float = 0.5
    buffer_size: int = 10000000
    buffer_scratch_dir: str | None = None
    # Prefetch samples in background threads that share the global RNG, so runs stop
    # being reproducible from the seed.
    prefetch: int = 0
    pin_memory: bool = False


@pydantic.dataclasses.dataclass
class OptimizerConfigSchema:
    """Configuration schema for the optimizer."""

    actor_lr: float = 3.0e-4
    # OmegaConf interpolations, resolved to floats before use.
    critic_lr: float = "${training.optimizer.actor_lr}"  # type: ignore[assignment]
    alpha_lr: float = "${training.optimizer.actor_lr}"  # type: ignore[assignment]

    weight_decay: float = 0.0
    adam_eps: float = 1.0e-8

    T_max: int = 100000
    eta_min: float = 0.0


@pydantic.dataclasses.dataclass
class TrainingParametersConfigSchema:
    """Configuration schema for the training."""

    num_epochs: int = 100
    num_steps_per_epoch: int = 1000


@pydantic.dataclasses.dataclass
class CollectorConfigSchema:
    """Configuration schema for the collector."""

    total_frames: int = -1
    frames_per_batch: int = 64
    storage_device: str = "cpu"


@pydantic.dataclasses.dataclass
class RLTrainingConfigSchema(BaseTrainingConfigSchema):
    """Configuration schema for the RL experiment."""

    collector: CollectorConfigSchema = field(default_factory=CollectorConfigSchema)
    replay_buffer: ReplayBufferConfigSchema = field(default_factory=ReplayBufferConfigSchema)

    loss: LossConfigSchema = field(default_factory=LossConfigSchema)
    optimizer: OptimizerConfigSchema = field(default_factory=OptimizerConfigSchema)
    parameters: TrainingParametersConfigSchema = field(
        default_factory=TrainingParametersConfigSchema
    )


@pydantic.dataclasses.dataclass
class RLPolicyConfigSchema(BasePolicyConfigSchema):
    model_path: str = ""
