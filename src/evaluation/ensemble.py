"""Evaluate an ensemble of actors trained with different seeds (#67).

The ensemble acts with the mean of its members' actions. Each member sees the
features normalised with the observation statistics saved with it, as in training.

Usage:
    uv run python -m evaluation.ensemble <config name> <model.pth> [<model.pth> ...]

It evaluates on the config's evaluation split and prints the metrics.
"""

import os
import sys
from collections.abc import Callable
from typing import cast

import omegaconf
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict, TensorDictBase
from torch import Tensor, nn
from torchrl.envs.transforms import VecNormV2
from torchrl.envs.utils import ExplorationType, set_exploration_type

import config.run  # noqa: F401  registers the config schemas
import rl.utils as utils
from config.run import EvaluationRunConfigSchema
from evaluation.evaluate import evaluate
from evaluation.run_evaluation import load_actor, make_eval_env


def _loc_scale(model: nn.ModuleList) -> tuple[Tensor, Tensor]:
    """Loc and scale of the features in the observation statistics saved with a
    model."""
    loc, scale = cast(VecNormV2, model[-1])._get_loc_scale()
    return loc["features"], scale["features"]


def seed_ensemble(
    models: list[nn.ModuleList], exploration_type: ExplorationType
) -> Callable[[TensorDictBase], TensorDictBase]:
    """Policy acting with the mean action of the models' actors.

    The env must normalise the features with the first model's statistics (load_actor);
    each member renormalises them with its own.
    """
    loc_0, scale_0 = _loc_scale(models[0])
    members = [(*_loc_scale(model), model[0]) for model in models]

    def policy(tensordict: TensorDictBase) -> TensorDictBase:
        raw = tensordict["features"] * scale_0 + loc_0
        actions = []
        for loc, scale, actor in members:
            observation = TensorDict(
                features=(raw - loc) / scale,
                weights=tensordict["weights"],
                batch_size=tensordict.batch_size,
            )
            with set_exploration_type(exploration_type):
                actions.append(actor(observation)["action"])
        return tensordict.set("action", torch.stack(actions).mean(0))

    return policy


def main() -> None:
    """Print the evaluation metrics of the ensemble of the given saved models."""
    config_name, paths = sys.argv[1], sys.argv[2:]
    with initialize_config_dir(version_base=None, config_dir=os.path.abspath("src/cfg")):
        cfg = omegaconf.OmegaConf.to_object(compose(config_name=config_name))
    config = cast(EvaluationRunConfigSchema, cfg)  # uses .evaluation and .run_parameters
    device = utils.get_device(config.run_parameters.device)
    models = [torch.load(path, weights_only=False, map_location=device) for path in paths]
    eval_env = make_eval_env(config, device)
    load_actor(eval_env, models[0])
    for model in models:
        model[0].eval()
    exploration_type = ExplorationType.from_str(config.evaluation.parameters.exploration_type)
    metrics, _ = evaluate(eval_env, seed_ensemble(models, exploration_type), config.evaluation)
    for key, value in metrics.items():
        print(f"{key}: {value:.6g}")


if __name__ == "__main__":
    main()
