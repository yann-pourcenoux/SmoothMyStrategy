"""Tests that the SAC agent is shared across ETFs and transfers to other ETF sets."""

import unittest

import pytest
import torch
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type

from config.rl import LossConfigSchema, RLAgentConfigSchema
from environment.signal_action import SignalActionEnv
from environment.test.utils import create_env
from environment.utils import apply_transforms, get_observation_norm, load_observation_norm
from rl.agents import make_sac_agent
from rl.losses import make_loss_module
from rl.models import LayerNormNoAffine, MeanPoolConcat, PerETFActor, PerETFCritic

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

    def test_default_alpha_is_fixed(self):
        """By default the entropy weight stays at 0.05 and is not trained."""
        loss_module, _ = make_loss_module(self.model, LossConfigSchema())
        assert loss_module.log_alpha.exp().item() == pytest.approx(0.05)
        assert not loss_module.log_alpha.requires_grad
        # train.train skips the alpha step when its loss has no gradient
        assert not loss_module._alpha_loss(torch.zeros(3)).requires_grad

    def test_layer_norm_and_five_critics(self):
        """layer_norm adds a LayerNorm to every hidden layer of the actor and critic,
        and num_qvalue_nets=5 trains five Q-networks."""
        model, _ = make_sac_agent(
            self.env,
            _make_env(TICKERS),
            RLAgentConfigSchema(hidden_sizes=(8, 8), layer_norm=True),
            device="cpu",
        )
        for net, expected in ((model[0], 2), (model[1], 2)):
            norms = [m for m in net.modules() if isinstance(m, LayerNormNoAffine)]
            assert len(norms) == expected
        hidden = torch.randn(4, 8) * 10 + 3
        normalised = LayerNormNoAffine()(hidden)
        torch.testing.assert_close(normalised.mean(-1), torch.zeros(4), atol=1e-5, rtol=0)

        loss_module, _ = make_loss_module(model, LossConfigSchema(num_qvalue_nets=5))
        assert loss_module.qvalue_network_params.batch_size == torch.Size([5])
        td = self.env.rollout(5, model[0]).reshape(-1)
        losses = loss_module(td)
        losses["loss_qvalue"].backward()
        assert all(p.grad is not None for p in loss_module.qvalue_network_params.values(True, True))

    def test_attention_mixer(self):
        """With the attention mixer the actor stays permutation-equivariant, the critic
        invariant, both fit other ETF counts, and the SAC loss trains them."""
        model, actor = make_sac_agent(
            self.env,
            _make_env(TICKERS),
            RLAgentConfigSchema(hidden_sizes=(8, 8), mixer="attention"),
            device="cpu",
        )
        model.eval()
        td = self.env.rollout(5, actor)
        td = td["next"].set("action", td["action"])
        permutation = torch.tensor([2, 0, 1])
        permuted = td.clone()
        permuted["features"] = td["features"][..., permutation, :]
        permuted["action"] = td["action"][..., permutation]
        permuted["weights"] = td["weights"][..., torch.tensor([2, 0, 1, 3])]
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            torch.testing.assert_close(
                actor(permuted.clone())["action"], actor(td.clone())["action"][..., permutation]
            )
            torch.testing.assert_close(
                model[1](permuted)["state_action_value"], model[1](td.clone())["state_action_value"]
            )
            other = _make_env(["IS3N.DE"])
            load_observation_norm(other, get_observation_norm(self.env))
            assert other.rollout(3, actor)["action"].shape[-1] == 1

        model.train()
        loss_module, _ = make_loss_module(model, LossConfigSchema())
        losses = loss_module(self.env.rollout(5, actor).reshape(-1))
        (losses["loss_qvalue"] + losses["loss_actor"]).backward()
        grads = [p.grad for p in loss_module.qvalue_network_params.values(True, True)]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)

    def test_unknown_mixer(self):
        with pytest.raises(ValueError, match="Unknown mixer"):
            make_sac_agent(self.env, _make_env(TICKERS), RLAgentConfigSchema(mixer="gru"), "cpu")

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


class TestEncoderMixerHead(unittest.TestCase):
    """The identity encoder and mean-pool mixer reproduce the model before the split."""

    def test_matches_unsplit_model(self):
        torch.manual_seed(0)
        actor = PerETFActor(nn.Identity(), MeanPoolConcat(), num_cells=(8, 8))
        critic = PerETFCritic(nn.Identity(), num_cells=(8, 8))
        features, action = torch.randn(4, 3, 5), torch.randn(4, 3)
        weights = torch.softmax(torch.randn(4, 4), dim=-1)

        # The unsplit forward passes, run on the same weights
        etf = torch.cat([features, weights[..., :-1, None]], dim=-1)
        cash = weights[..., -1:]
        context = torch.cat([etf.mean(dim=-2), cash], dim=-1).unsqueeze(-2)
        actor_input = torch.cat([etf, context.expand(4, 3, -1)], dim=-1)
        expected_params = actor.head(actor_input).transpose(-1, -2).flatten(-2)
        encoded = critic.per_etf(torch.cat([etf, action[..., None]], dim=-1))
        expected_q = critic.head(torch.cat([encoded.mean(dim=-2), cash], dim=-1))

        torch.testing.assert_close(actor(features, weights), expected_params, rtol=0, atol=0)
        torch.testing.assert_close(critic(features, weights, action), expected_q, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
