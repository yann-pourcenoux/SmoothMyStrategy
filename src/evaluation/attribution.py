"""Attribution diagnostics: which observation features a trained actor uses.

For each feature (one column of the observation ``features``), reports:

- ``action_l1``: mean L1 change of the actions when the feature is shuffled across the
  ETFs of each step, on the states of the unshuffled evaluation rollout.
- ``delta_excess_log_return_ann``: change in ``eval/excess_log_return_ann`` when the
  evaluation is re-run with the feature shuffled in the actor's input.
- ``integrated_gradients``: mean absolute integrated gradients of the action means
  (``loc``) from the zero baseline, which is the normalised feature mean.

Shuffling within a step keeps that date's distribution and the time structure. With a
single ETF it changes nothing. Attribution shows what the policy uses, not what helps.

Example:
    uv run python -m evaluation.attribution --config-name eval_single_ticker \\
        policy.model_path=path/to/model.pth
"""

from collections.abc import Callable
from typing import cast

import hydra
import omegaconf
import pandas as pd
import torch
from omegaconf import DictConfig
from tensordict import TensorDict, TensorDictBase
from torch import Tensor
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor

import rl.utils as utils
from config.evaluation import EvaluationConfigSchema
from config.rl import RLPolicyConfigSchema
from config.run import EvaluationRunConfigSchema
from environment.base import BaseTradingEnv
from evaluation.evaluate import evaluate
from evaluation.run_evaluation import load_actor, make_eval_env

EXCESS = "eval/excess_log_return_ann"


def shuffle_feature(features: Tensor, feature: int, generator: torch.Generator) -> Tensor:
    """Permute column ``feature`` of ``[..., num_tickers, num_features]`` across the
    ETFs, with its own permutation for every leading index (step)."""
    permutation = torch.rand(features.shape[:-1], generator=generator).argsort(dim=-1)
    shuffled = features.clone()
    shuffled[..., feature] = features[..., feature].gather(-1, permutation.to(features.device))
    return shuffled


def integrated_gradients(actor: ProbabilisticActor, states: TensorDict, num_steps: int = 32):
    """Mean absolute integrated gradients of the action means with respect to each
    feature, from the zero baseline.

    For each ETF's ``loc``, a feature's attribution sums over the input ETFs, since the
    mixer lets one ETF's features move another's action.

    Args:
        actor: Actor reading ``features`` and ``weights`` and giving ``loc``.
        states: Observations with ``features`` of shape ``[S, num_tickers, num_features]``.
        num_steps: Number of steps of the midpoint Riemann sum along the path.

    Returns:
        Tensor: ``[num_features]``, averaged over states and ETFs.
    """
    features, weights = states["features"], states["weights"]
    grads = torch.zeros(features.shape[-2:-1] + features.shape, device=features.device)
    for alpha in (torch.arange(num_steps) + 0.5) / num_steps:
        path = (alpha * features).requires_grad_()
        loc = actor.get_dist_params(
            TensorDict(features=path, weights=weights, batch_size=states.batch_size)
        )["loc"]
        for etf in range(loc.shape[-1]):
            grads[etf] += torch.autograd.grad(loc[..., etf].sum(), path, retain_graph=True)[0]
    attributions = (features * grads / num_steps).sum(-2)  # [ETF out, S, num_features]
    return attributions.abs().mean((0, 1))


def _policy(
    actor: ProbabilisticActor,
    exploration_type: ExplorationType,
    feature: int | None = None,
    generator: torch.Generator | None = None,
    states: list[TensorDictBase] | None = None,
) -> Callable[[TensorDictBase], TensorDictBase]:
    """Policy acting with ``feature`` shuffled in the actor's input (env untouched),
    optionally recording the unshuffled observations into ``states``."""

    def policy(tensordict: TensorDictBase) -> TensorDictBase:
        observation = tensordict.select("features", "weights")
        if states is not None:
            states.append(observation.clone())
        if feature is not None:
            assert generator is not None
            observation["features"] = shuffle_feature(observation["features"], feature, generator)
        with set_exploration_type(exploration_type):
            return tensordict.set("action", actor(observation)["action"])

    return policy


def attribution(
    eval_env: BaseTradingEnv,
    actor: ProbabilisticActor,
    config: EvaluationConfigSchema,
    seed: int,
) -> pd.DataFrame:
    """Shuffle importance and integrated gradients per feature of the observation.

    Each shuffle draws from a generator seeded with ``seed``, so the table is
    reproducible.
    """
    actor.eval()
    exploration_type = ExplorationType.from_str(config.parameters.exploration_type)
    records: list[TensorDictBase] = []
    baseline = evaluate(eval_env, _policy(actor, exploration_type, states=records), config)[0]
    # Out of inference mode, so the integrated gradients can backpropagate
    states = TensorDict.cat(records).clone()

    with torch.no_grad(), set_exploration_type(exploration_type):
        actions = actor(states.clone())["action"]
    rows = []
    for feature in range(states["features"].shape[-1]):
        generator = torch.Generator().manual_seed(seed)
        shuffled = states.clone().set(
            "features", shuffle_feature(states["features"], feature, generator)
        )
        with torch.no_grad(), set_exploration_type(exploration_type):
            action_l1 = (actor(shuffled)["action"] - actions).abs().sum(-1).mean().item()
        generator = torch.Generator().manual_seed(seed)
        policy = _policy(actor, exploration_type, feature, generator)
        excess = evaluate(eval_env, policy, config)[0][EXCESS]
        rows.append(
            {
                "action_l1": action_l1,
                "delta_excess_log_return_ann": excess - baseline[EXCESS],
            }
        )
    table = pd.DataFrame(rows, index=pd.Index(eval_env.technical_indicators, name="feature"))
    table["integrated_gradients"] = integrated_gradients(actor, states).detach().cpu().numpy()
    return table


@hydra.main(version_base=None, config_path="../cfg", config_name="evaluation")
def main(cfg: DictConfig) -> None:
    """Print the attribution table of the saved model at ``policy.model_path``."""
    config = cast(EvaluationRunConfigSchema, omegaconf.OmegaConf.to_object(cfg))
    if not isinstance(config.policy, RLPolicyConfigSchema):
        raise ValueError("Attribution needs an RL policy with policy.model_path.")
    torch.manual_seed(config.run_parameters.seed)
    device = utils.get_device(config.run_parameters.device)
    eval_env = make_eval_env(config, device)
    actor = load_actor(eval_env, torch.load(config.policy.model_path, weights_only=False))
    table = attribution(eval_env, actor, config.evaluation, config.run_parameters.seed)
    print(table.to_markdown(floatfmt=".4g"))


if __name__ == "__main__":
    main()
