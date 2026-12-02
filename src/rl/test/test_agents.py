"""Tests that the SAC agent is shared across ETFs and transfers to other ETF sets."""

import unittest

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from config.rl import RLAgentConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, get_observation_norm, load_observation_norm
from rl.agents import make_sac_agent

TICKERS = ["SXR8.DE", "EUNK.DE", "IS3N.DE"]


def _make_env(tickers: list[str]):
    return apply_transforms(create_env(SignalActionEnv, batch_size=2, tickers=tickers))


class TestPerETFAgent(unittest.TestCase):
    """The actor is permutation-equivariant, the critic invariant, and both fit any
    ETFs."""

    def setUp(self):
        torch.manual_seed(0)
        self.env = _make_env(TICKERS)
        self.model, self.actor = make_sac_agent(
            self.env,
            _make_env(TICKERS),
            RLAgentConfigSchema(hidden_sizes=(8, 8)),
            device="cpu",
        )
        self.model.eval()
        td = self.env.rollout(5, self.actor)
        self.td = td["next"].set("action", td["action"])

    def _permute(self, permutation: torch.Tensor):
        td = self.td.clone()
        td["features"] = td["features"][..., permutation, :]
        td["action"] = td["action"][..., permutation]
        cash = torch.tensor([len(permutation)])
        td["weights"] = td["weights"][..., torch.cat([permutation, cash])]
        return td

    def test_permuting_etfs(self):
        """Permuting the ETFs permutes the actions and leaves the Q-value unchanged."""
        permutation = torch.tensor([2, 0, 1])
        permuted = self._permute(permutation)
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            torch.testing.assert_close(
                self.actor(permuted.clone())["action"],
                self.actor(self.td.clone())["action"][..., permutation],
            )
            torch.testing.assert_close(
                self.model[1](permuted)["state_action_value"],
                self.model[1](self.td.clone())["state_action_value"],
            )

    def test_runs_on_other_etfs(self):
        """The same model runs on an env with a different ETF set and count."""
        for tickers in (["IS3N.DE"], ["EUNK.DE", "SXR8.DE"]):
            env = _make_env(tickers)
            load_observation_norm(env, get_observation_norm(self.env))
            with torch.no_grad():
                td = env.rollout(5, self.actor)
                q = self.model[1](td)["state_action_value"]
            self.assertEqual(td["action"].shape[-1], len(tickers))
            self.assertEqual(q.shape[-1], 1)


if __name__ == "__main__":
    unittest.main()
