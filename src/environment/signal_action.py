"""Module to define the environment to trade stocks."""

import torch
from tensordict import TensorDict
from torch import Tensor
from torchrl.data import Bounded

from environment.base import BaseTradingEnv


class SignalActionEnv(BaseTradingEnv):
    """Class to define the trading environment."""

    batch_locked: bool = False

    def _convert_actions(self, tensordict: TensorDict) -> Tensor:
        """Convert fractions of portfolio value to number of shares to trade.

        Positive values buy, negative values sell.
        """
        portfolio_value = tensordict["cash"] + torch.sum(
            tensordict["num_shares_owned"] * tensordict["adj_close"], dim=-1, keepdim=True
        )
        tensordict["action"] = tensordict["action"] * portfolio_value / tensordict["adj_close"]
        return tensordict

    def _get_action_spec(self) -> Bounded:
        return Bounded(
            shape=self.batch_size + (self._num_tickers,),
            low=-1,
            high=1,
            device=self.device,
        )
