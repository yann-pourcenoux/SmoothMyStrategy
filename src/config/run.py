"""Module that contains the config schemas."""

import datetime
import os
from dataclasses import field

import pydantic
import torch
from hydra.core.config_store import ConfigStore

from config.base import (
    BaseAgentConfigSchema,
    BasePolicyConfigSchema,
    BaseTrainingConfigSchema,
)
from config.environment import EnvironmentConfigSchema
from config.evaluation import EvaluationConfigSchema
from config.quant import QuantAgentConfigSchema, QuantPolicyConfigSchema
from config.rl import RLAgentConfigSchema, RLPolicyConfigSchema, RLTrainingConfigSchema
from data.universe import universe_clusters

# Time splits as (first, last) dates; None means up to the latest price. The gaps
# between them are the embargo. Only a final run (run_parameters.final_test) uses test.
SPLITS = {
    "train": ("2010-01-01", "2018-06-30"),
    "validation": ("2018-10-01", "2021-12-31"),
    "test": ("2022-04-01", None),
}


def check_in_split(name: str, environment: EnvironmentConfigSchema, split: str) -> None:
    """Raise if the environment period is not inside the split."""
    start, end = environment.start_date, environment.end_date
    first, last = SPLITS[split]
    to_date = datetime.date.fromisoformat
    if (
        start is None
        or to_date(start) < to_date(first)
        or (last is not None and (end is None or to_date(end) > to_date(last)))
    ):
        raise ValueError(
            f"{name} period {start} to {end} is outside the {split} split "
            f"{first} to {last or 'latest'}"
        )


@pydantic.dataclasses.dataclass
class LoggingConfigSchema:
    """Configuration schema for logging."""

    logging_directory: str = "outputs"
    experiment: str | None = None
    project: str = "debug"
    online: bool = True

    def __post_init__(self):
        if self.logging_directory:
            os.makedirs(self.logging_directory, exist_ok=True)


@pydantic.dataclasses.dataclass
class RunParameters:
    seed: int = 0
    device: str | None = None
    final_test: bool = False

    def __post_init__(self):
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"


@pydantic.dataclasses.dataclass
class BaseTrainingRunConfigSchema:
    """Configuration schema to train a model."""

    training: BaseTrainingConfigSchema = field(default_factory=BaseTrainingConfigSchema)
    logging: LoggingConfigSchema = field(default_factory=LoggingConfigSchema)
    evaluation: EvaluationConfigSchema = field(default_factory=EvaluationConfigSchema)
    run_parameters: RunParameters = field(default_factory=RunParameters)
    agent: BaseAgentConfigSchema = field(default_factory=BaseAgentConfigSchema)

    @pydantic.model_validator(mode="after")
    def check_train_eval_split(self) -> "BaseTrainingRunConfigSchema":
        """Reject eval tickers, clusters or dates seen in training, or a too small
        pool."""
        pool = self.training.loading.tickers
        num_tickers = self.training.environment.num_tickers_per_episode
        if len(pool) < num_tickers:
            raise ValueError(
                f"Training pool has {len(pool)} tickers, fewer than "
                f"num_tickers_per_episode={num_tickers}"
            )
        overlap = sorted(set(pool) & set(self.evaluation.loading.tickers))
        if overlap:
            raise ValueError(f"Evaluation tickers are in the training pool: {overlap}")
        train_clusters = universe_clusters(self.training.loading.universe)
        eval_clusters = universe_clusters(self.evaluation.loading.universe)
        shared = {
            cluster: (
                [t for t in pool if train_clusters[t] == cluster],
                [t for t in self.evaluation.loading.tickers if eval_clusters[t] == cluster],
            )
            for cluster in sorted({train_clusters[t] for t in pool})
            if cluster in {eval_clusters[t] for t in self.evaluation.loading.tickers}
        }
        if shared:
            raise ValueError(
                "Correlation clusters on both the training and evaluation sides "
                f"(cluster: (training tickers, evaluation tickers)): {shared}"
            )
        check_in_split("Training", self.training.environment, "train")
        eval_split = "test" if self.run_parameters.final_test else "validation"
        check_in_split("Evaluation", self.evaluation.environment, eval_split)
        return self


@pydantic.dataclasses.dataclass
class EvaluationRunConfigSchema:
    logging: LoggingConfigSchema = field(default_factory=LoggingConfigSchema)
    evaluation: EvaluationConfigSchema = field(default_factory=EvaluationConfigSchema)
    policy: BasePolicyConfigSchema = field(default_factory=BasePolicyConfigSchema)
    run_parameters: RunParameters = field(default_factory=RunParameters)

    @pydantic.model_validator(mode="after")
    def check_split(self) -> "EvaluationRunConfigSchema":
        """Reject an evaluation period outside validation (test if final_test)."""
        eval_split = "test" if self.run_parameters.final_test else "validation"
        check_in_split("Evaluation", self.evaluation.environment, eval_split)
        return self


@pydantic.dataclasses.dataclass
class CalibrationRunConfigSchema(BaseTrainingConfigSchema):
    """Configuration schema for the quant experiment."""

    agent: QuantAgentConfigSchema = field(default_factory=QuantAgentConfigSchema)


@pydantic.dataclasses.dataclass
class TrainingConfigRunSchema(BaseTrainingRunConfigSchema):
    training: RLTrainingConfigSchema = field(default_factory=RLTrainingConfigSchema)
    agent: RLAgentConfigSchema = field(default_factory=RLAgentConfigSchema)


@pydantic.dataclasses.dataclass
class RLEvaluationRunConfigSchema(EvaluationRunConfigSchema):
    policy: RLPolicyConfigSchema = field(default_factory=RLPolicyConfigSchema)


@pydantic.dataclasses.dataclass
class QuantEvaluationRunConfigSchema(EvaluationRunConfigSchema):
    policy: QuantPolicyConfigSchema = field(default_factory=QuantPolicyConfigSchema)


cs = ConfigStore.instance()

cs.store(name="calibration", node=CalibrationRunConfigSchema())
# Stored as classes: their default pool and dates would fail the split validation
cs.store(name="training", node=TrainingConfigRunSchema)
cs.store(name="rl_evaluation", node=RLEvaluationRunConfigSchema)
cs.store(name="quant_evaluation", node=QuantEvaluationRunConfigSchema)
