"""Module to create agents to be trained using reinforcement learning."""

import torch
from tensordict import NestedKey
from tensordict.nn import InteractionType, TensorDictModule, TensorDictSequential
from tensordict.nn.distributions import NormalParamExtractor
from torch import nn
from torchrl.envs import EnvBase
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ProbabilisticActor, ValueOperator
from torchrl.modules.distributions import TanhNormal

from config.rl import RLAgentConfigSchema
from rl.models import (
    AttentionMixer,
    LayerNormNoAffine,
    MeanPoolConcat,
    PerETFActor,
    PerETFCritic,
    get_activation,
)


def make_sac_agent(
    train_env: EnvBase,
    eval_env: EnvBase,
    config: RLAgentConfigSchema,
    device,
) -> tuple[nn.ModuleList, ProbabilisticActor]:
    """Make SAC agent."""
    in_keys: list[NestedKey] = ["features", "weights"]
    action_spec = train_env.action_spec
    if train_env.batch_size:
        action_spec = action_spec[(0,) * len(train_env.batch_size)]
    mlp_kwargs = {"activation_class": get_activation(config.activation)}
    if config.mixer not in ("mean_pool", "attention"):
        raise ValueError(f"Unknown mixer {config.mixer!r}: use 'mean_pool' or 'attention'")
    attention = config.mixer == "attention"
    if config.layer_norm:
        # Linear, LayerNorm, activation in every hidden layer of the actor and critic
        mlp_kwargs["norm_class"] = LayerNormNoAffine

    # Define Actor Network
    actor_extractor = NormalParamExtractor(
        scale_mapping=f"biased_softplus_{config.default_policy_scale}",
        scale_lb=config.scale_lb,  # type: ignore[arg-type]  # mypy rejects float as numbers.Number
    )
    # The model sees one day of features, so the encoders pass them through as is
    actor_module = TensorDictSequential(
        TensorDictModule(
            PerETFActor(
                nn.Identity(),
                AttentionMixer() if attention else MeanPoolConcat(),
                num_cells=config.hidden_sizes,
                **mlp_kwargs,
            ),
            in_keys=in_keys,
            out_keys=["params"],
        ),
        TensorDictModule(actor_extractor, in_keys=["params"], out_keys=["loc", "scale"]),
    )
    # Every ETF has the same bounds; scalars let the actor run on any number of ETFs
    dist_kwargs = {
        "low": action_spec.space.low.min(),
        "high": action_spec.space.high.max(),
        "tanh_loc": False,
    }
    actor = ProbabilisticActor(
        spec=action_spec,
        in_keys=["loc", "scale"],
        module=actor_module,
        distribution_class=TanhNormal,
        distribution_kwargs=dist_kwargs,
        default_interaction_type=InteractionType.RANDOM,
        return_log_prob=False,
    )

    # Define Critic Network
    qvalue = ValueOperator(
        in_keys=in_keys + ["action"],
        module=PerETFCritic(
            nn.Identity(),
            num_cells=config.hidden_sizes,
            mixer=AttentionMixer() if attention else None,
            **mlp_kwargs,
        ),
    )

    model = nn.ModuleList([actor, qvalue]).to(device)

    # init nets
    model.eval()
    with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM):
        td = eval_env.reset()
        td = td.to(device)
        for net in model:
            net(td)
    del td
    eval_env.close()
    model.train()

    return model, model[0]


def split_critic_params(critic_params):
    critic1_params = []
    critic2_params = []

    for param in critic_params:
        data1, data2 = param.data.chunk(2, dim=0)
        critic1_params.append(nn.Parameter(data1))
        critic2_params.append(nn.Parameter(data2))
    return critic1_params, critic2_params
