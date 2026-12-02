"""Module to create the models that will define agents."""

import torch
from torch import Tensor, nn
from torchrl.modules import MLP


def get_activation(activation):
    if activation == "relu":
        return nn.ReLU
    elif activation == "tanh":
        return nn.Tanh
    elif activation == "leaky_relu":
        return nn.LeakyReLU
    else:
        raise NotImplementedError


def _per_etf_inputs(features: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Add each ETF's portfolio weight to its features; return them and the cash weight.

    Args:
        features: Normalised per-ETF features, ``[..., num_tickers, num_features]``.
        weights: Per-ETF portfolio weights then the cash weight, ``[..., num_tickers + 1]``.
    """
    return torch.cat([features, weights[..., :-1, None]], dim=-1), weights[..., -1:]


class PerETFActor(nn.Module):
    """Actor sharing one network across ETFs, so it fits any ETF set, order and count.

    Each ETF gets its own features plus a context pooled over ETFs (mean features and
    cash weight). Reordering the ETFs reorders the outputs the same way.
    """

    def __init__(self, **mlp_kwargs):
        super().__init__()
        self.net = MLP(out_features=2, **mlp_kwargs)

    def forward(self, features: Tensor, weights: Tensor) -> Tensor:
        etf, cash = _per_etf_inputs(features, weights)
        context = torch.cat([etf.mean(dim=-2), cash], dim=-1).unsqueeze(-2)
        out = self.net(torch.cat([etf, context.expand(*etf.shape[:-1], -1)], dim=-1))
        # [..., num_tickers, 2] -> [..., 2 * num_tickers]: all locs, then all scales
        return out.transpose(-1, -2).flatten(-2)


class PerETFCritic(nn.Module):
    """Q-value from a shared per-ETF encoder on (features, action), mean-pooled over
    ETFs.

    The pooling makes the Q-value independent of the ETF order and count.
    """

    def __init__(self, num_cells, **mlp_kwargs):
        super().__init__()
        self.encoder = MLP(num_cells=num_cells[:-1], out_features=num_cells[-1], **mlp_kwargs)
        self.head = MLP(num_cells=num_cells[-1:], out_features=1, **mlp_kwargs)

    def forward(self, features: Tensor, weights: Tensor, action: Tensor) -> Tensor:
        etf, cash = _per_etf_inputs(features, weights)
        encoded = self.encoder(torch.cat([etf, action[..., None]], dim=-1))
        return self.head(torch.cat([encoded.mean(dim=-2), cash], dim=-1))
