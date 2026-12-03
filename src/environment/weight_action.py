"""Module to define the environment with weight-based actions."""

from tensordict import TensorDict
from torch import Tensor
from torchrl.data import Bounded

from environment.base import BaseTradingEnv


class WeightActionEnv(BaseTradingEnv):
    """DCA (dollar-cost averaging) environment: buy-only by design.

    Input actions represent portfolio weights (distribution) rather than direct trading
    signals. The actions are normalized weights that determine how to allocate available
    cash across assets. Each step it spends a fraction of available cash per ETF and
    never sells; this is intended, not a missing feature. Monthly deposits come from
    `monthly_cash` in EnvironmentConfigSchema, handled in BaseTradingEnv.
    """

    batch_locked: bool = False
    # Buy-only: allocating cash is the agent's job, so start with a cash share
    start_invested: bool = False

    def _convert_actions(self, tensordict: TensorDict) -> Tensor:
        """Convert portfolio weights to number of shares to buy.

        Args:
            tensordict: TensorDict containing action weights and market data.

        Returns:
            TensorDict with processed actions representing shares to purchase.
        """
        action = tensordict["action"]
        # Scale weights summing above 1 down to 1; weights summing to 1 or less are unchanged.
        weights = action / action.sum(-1, keepdim=True).clamp(min=1)
        # Convert weights to shares: weight * available_cash / price_per_share
        tensordict["action"] = weights * tensordict["cash"] / tensordict["adj_close"]
        return tensordict

    def _get_action_spec(self) -> Bounded:
        """Define the action specification for portfolio weights.

        Returns:
            Bounded action space with weights between 0 and 1 for each ticker.
        """
        return Bounded(
            shape=self.batch_size + (self._num_tickers,),
            low=0,
            high=1,
            device=self.device,
        )
