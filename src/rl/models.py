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


class LayerNormNoAffine(nn.Module):
    """LayerNorm over the last dim without a learned scale and shift, so it fits any
    layer width; the next linear layer can rescale."""

    def forward(self, x: Tensor) -> Tensor:
        return nn.functional.layer_norm(x, x.shape[-1:])


def _per_etf_inputs(features: Tensor, weights: Tensor) -> tuple[Tensor, Tensor]:
    """Add each ETF's portfolio weight to its features; return them and the cash weight.

    Args:
        features: Normalised per-ETF features, ``[..., num_tickers, num_features]``.
        weights: Per-ETF portfolio weights then the cash weight, ``[..., num_tickers + 1]``.
    """
    return torch.cat([features, weights[..., :-1, None]], dim=-1), weights[..., -1:]


class MeanPoolConcat(nn.Module):
    """Mixer giving each ETF its own encoding plus the mean over ETFs and the cash
    weight.

    ``[..., N, D]`` and ``[..., 1]`` -> ``[..., N, 2 * D + 1]``. The mean makes it
    permutation-equivariant over ETFs.
    """

    def forward(self, h: Tensor, cash: Tensor) -> Tensor:
        context = torch.cat([h.mean(dim=-2), cash], dim=-1).unsqueeze(-2)
        return torch.cat([h, context.expand(*h.shape[:-1], -1)], dim=-1)


class AttentionMixer(nn.Module):
    """Mixer letting each ETF attend to the others and to a cash token.

    ``[..., N, D]`` and ``[..., 1]`` -> ``[..., N, d_model]``. Self-attention without a
    positional encoding keeps it permutation-equivariant over ETFs and fits any N. The
    cash token carries the cash weight and is dropped from the output.
    """

    def __init__(self, d_model: int = 64, num_heads: int = 4, num_layers: int = 1):
        super().__init__()
        self.embed = nn.LazyLinear(d_model)
        self.cash_embed = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, num_heads, dim_feedforward=2 * d_model, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, h: Tensor, cash: Tensor) -> Tensor:
        tokens = torch.cat([self.embed(h), self.cash_embed(cash).unsqueeze(-2)], dim=-2)
        mixed = self.encoder(tokens.reshape(-1, *tokens.shape[-2:])).reshape(tokens.shape)
        return mixed[..., :-1, :]


class PerETFActor(nn.Module):
    """Actor sharing one network across ETFs, so it fits any ETF set, order and count.

    Per-ETF encoder, then the ETF's portfolio weight, then a permutation-equivariant
    mixer across ETFs, then a per-ETF head giving (loc, scale). Reordering the ETFs
    reorders the outputs the same way.

    Args:
        encoder: Per-ETF encoder of the features, ``[..., N, F] -> [..., N, D]``.
        mixer: Mixer across ETFs, called with the encodings and the cash weight.
    """

    def __init__(self, encoder: nn.Module, mixer: nn.Module, **mlp_kwargs):
        super().__init__()
        self.encoder = encoder
        self.mixer = mixer
        self.head = MLP(out_features=2, **mlp_kwargs)

    def forward(self, features: Tensor, weights: Tensor) -> Tensor:
        h, cash = _per_etf_inputs(self.encoder(features), weights)
        out = self.head(self.mixer(h, cash))
        # [..., num_tickers, 2] -> [..., 2 * num_tickers]: all locs, then all scales
        return out.transpose(-1, -2).flatten(-2)


class PerETFCritic(nn.Module):
    """Q-value from a per-ETF encoder, then a per-ETF MLP on (encoding, weight, action),
    mean-pooled over ETFs, then a head on the pooled value and the cash weight.

    The pooling makes the Q-value independent of the ETF order and count.

    Args:
        encoder: Per-ETF encoder of the features, ``[..., N, F] -> [..., N, D]``.
        mixer: Optional mixer across ETFs of (encoding, weight, action), called with the
            cash weight before the per-ETF MLP.
    """

    def __init__(self, encoder: nn.Module, num_cells, mixer: nn.Module | None = None, **mlp_kwargs):
        super().__init__()
        self.encoder = encoder
        self.mixer = mixer
        self.per_etf = MLP(num_cells=num_cells[:-1], out_features=num_cells[-1], **mlp_kwargs)
        self.head = MLP(num_cells=num_cells[-1:], out_features=1, **mlp_kwargs)

    def forward(self, features: Tensor, weights: Tensor, action: Tensor) -> Tensor:
        h, cash = _per_etf_inputs(self.encoder(features), weights)
        x = torch.cat([h, action[..., None]], dim=-1)
        if self.mixer is not None:
            x = self.mixer(x, cash)
        per_etf = self.per_etf(x)
        return self.head(torch.cat([per_etf.mean(dim=-2), cash], dim=-1))
