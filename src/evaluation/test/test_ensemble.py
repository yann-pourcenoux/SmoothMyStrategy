"""Tests for the seed-ensemble evaluation."""

import torch
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from config.rl import RLAgentConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, get_observation_norm, load_observation_norm
from evaluation.ensemble import seed_ensemble
from rl.agents import make_sac_agent

TICKERS = ["SXR8.DE", "EUNK.DE"]


def _make_env():
    return apply_transforms(create_env(SignalActionEnv, batch_size=2, tickers=TICKERS))


def _trained_model(seed: int, steps: int) -> nn.ModuleList:
    """A model with its own actor weights and observation statistics, as saved."""
    torch.manual_seed(seed)
    train_env = _make_env()
    model, _ = make_sac_agent(train_env, _make_env(), RLAgentConfigSchema(hidden_sizes=(8,)), "cpu")
    train_env.rollout(steps)
    model.append(get_observation_norm(train_env).frozen_copy())
    return model


def test_mean_of_members_with_their_own_statistics():
    """The ensemble's action is the mean of each member's action on the features
    normalised with that member's statistics."""
    models = [_trained_model(0, 20), _trained_model(1, 40)]
    deterministic = ExplorationType.DETERMINISTIC
    member_actions = []
    for model in models:
        env = _make_env()
        load_observation_norm(env, model[-1])
        with torch.no_grad(), set_exploration_type(deterministic):
            member_actions.append(model[0](env.reset())["action"])

    env = _make_env()
    load_observation_norm(env, models[0][-1])
    with torch.no_grad():
        action = seed_ensemble(models, deterministic)(env.reset())["action"]
    torch.testing.assert_close(action, torch.stack(member_actions).mean(0))
    assert not torch.allclose(member_actions[0], member_actions[1])
