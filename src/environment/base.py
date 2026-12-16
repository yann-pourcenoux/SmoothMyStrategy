"""Module to define the environment to trade stocks."""

import itertools
import math
from abc import abstractmethod
from typing import cast

import numpy as np
import pandas as pd
import torch
from tensordict import TensorDict
from torchrl.data import Composite, Unbounded
from torchrl.envs import EnvBase

from config.environment import EnvironmentConfigSchema
from data.container import DataContainer


def fixed_ticker_subsets(pool_size: int, size: int, count: int) -> torch.Tensor:
    """Return ``count`` distinct sorted subsets of ``size`` pool indices.

    The draw uses a fixed seed, so every run, arm and baseline gets the same subsets.
    When the pool has no more than ``count`` subsets, return all of them.
    """
    if math.comb(pool_size, size) <= count:
        return torch.tensor(list(itertools.combinations(range(pool_size), size)))
    generator = torch.Generator().manual_seed(0)
    subsets: set[tuple[int, ...]] = set()
    while len(subsets) < count:
        draw = torch.randperm(pool_size, generator=generator)[:size]
        subsets.add(tuple(sorted(draw.tolist())))
    return torch.tensor(sorted(subsets))


class BaseTradingEnv(EnvBase):
    """Class to define the base trading environment.

    The actions are supposed to a number of shares to buy or sell. It is on the child
    class to define the action space and define the actions mapping.

    With ``resample_tickers``, the env holds the whole ticker pool and draws
    ``config.num_tickers_per_episode`` tickers at every reset, shared by all batch
    elements. Without it (evaluation), the env holds ``config.num_ticker_subsets`` fixed
    subsets of that many tickers (see fixed_ticker_subsets) and each reset moves to the
    next one. A pool no larger than ``num_tickers_per_episode`` is a single subset.

    Without ``config.episode_length``, an episode spans the whole period and every pool
    ticker must have prices on every date. With it (training, needs
    ``resample_tickers``), each reset draws a start day, then the tickers among those
    with prices on every day of the window, so late-listed tickers can join.

    Execution assumption: the observation for day t includes day t's ``adj_close``, and the
    trade decided on day t fills at that same ``adj_close`` plus ``transaction_cost_bps``.
    This approximates a market-on-close order and is slightly optimistic.
    """

    batch_locked: bool = False
    # With an even initial split, start fully invested in equal weight, the reward
    # benchmark, so a policy that never trades scores about 0. False keeps a cash share.
    start_invested: bool = True

    def __init__(
        self,
        config: EnvironmentConfigSchema,
        data_container: DataContainer,
        seed: int | None = None,
        device: str = "cpu",
        resample_tickers: bool = False,
    ):
        batch_size = torch.Size([config.batch_size]) if config.batch_size is not None else None
        super().__init__(device=device, batch_size=batch_size)

        self._config = config
        self._env_data, self._num_time_steps, self._dates, self._pool_tickers = (
            data_container.get_env_data(config.start_date, config.end_date)
        )
        self._pool_size = len(self._pool_tickers)
        self._resample_tickers = resample_tickers
        if resample_tickers:
            self._num_tickers = config.num_tickers_per_episode
            if self._num_tickers > self._pool_size:
                raise ValueError(
                    f"Pool has {self._pool_size} tickers, fewer than "
                    f"num_tickers_per_episode={self._num_tickers}"
                )
            self._ticker_subsets = torch.arange(self._num_tickers)[None]
        else:
            self._num_tickers = min(config.num_tickers_per_episode, self._pool_size)
            self._ticker_subsets = fixed_ticker_subsets(
                self._pool_size, self._num_tickers, config.num_ticker_subsets
            )
        # Fixed subset of the first batch element; element b trades the next b-th subset,
        # and each reset moves on by the batch size
        self._num_elements = self.batch_size.numel() if self.batch_size else 1
        self._subset = -self._num_elements
        # Indices into the pool of the tickers the current episode trades: [num_tickers],
        # or [batch, num_tickers] with one fixed subset per batch element
        self._ticker_indices = self._ticker_subsets[0]
        self.technical_indicators = data_container._preprocessing_config.technical_indicators

        # Set up
        self._day = torch.zeros((), dtype=torch.int32)
        self._convert_to_list_tensors(self._env_data)
        self._set_episode_windows(data_container._loading_config.tickers)

        # Should be safe to remove, keeping in the meantime for debug
        self._make_spec()

        if seed is None:
            seed = int(torch.empty((), dtype=torch.int32).random_().item())
        self._set_seed(seed)

    @abstractmethod
    def _convert_actions(self, tensordict: TensorDict):
        pass

    @abstractmethod
    def _get_action_spec(self):
        pass

    # TODO(@yann.pourcenoux): Maybe this could be improved
    def _convert_to_list_tensors(self, dataframe: pd.DataFrame):
        # Only the columns something reads: prices, the deposit day and the features
        self.column_names = ["adj_close", "is_first_day_of_month", *self.technical_indicators]
        self.states_per_day = []
        for index in range(self._num_time_steps + 1):
            tensordict = TensorDict(
                {},
                batch_size=[],
                device=self.device,
            )
            for column in self.column_names:
                data = dataframe.loc[index, column]
                if self._pool_size > 1:
                    data = data.values
                else:
                    data = np.array([data])

                if data.dtype in [np.float32, np.float64]:
                    data = data.astype(np.float32)
                elif data.dtype in [np.int32, np.int64]:
                    data = data.astype(np.int32)

                tensordict[column] = torch.tensor(data=data, device=self.device)

            self.states_per_day.append(tensordict)

    def _set_episode_windows(self, tickers: list[str]):
        """Check the data covers the episodes and find their valid start days."""
        # Day, pool ticker: True where the ticker has prices and features
        available = ~torch.tensor(
            self._env_data[["adj_close", *self.technical_indicators]]
            .isna()
            .any(axis=1)
            .to_numpy()
            .reshape(self._num_time_steps + 1, self._pool_size)
        )
        # Last day of the current episode, then its first day
        self._end_day = self._num_time_steps
        self._start_day = 0
        self._episode_length = self._config.episode_length
        if self._episode_length is None:
            missing = sorted(set(tickers) - set(self._pool_tickers[available.all(0).numpy()]))
            if missing:
                raise ValueError(
                    f"Tickers without prices on every date: {missing}. Only an env with "
                    "episode_length can trade them."
                )
            return
        if not self._resample_tickers:
            raise ValueError("episode_length needs resample_tickers (training)")
        # An episode of episode_length steps covers episode_length + 1 days
        num_days = self._episode_length + 1
        missing_days = torch.cat(
            [torch.zeros(1, self._pool_size), torch.cumsum((~available).float(), dim=0)]
        )
        # Start day, pool ticker: True where the ticker has prices over the whole window
        self._window_tickers = missing_days[num_days:] == missing_days[:-num_days]
        self._valid_starts = torch.nonzero(
            self._window_tickers.sum(-1) >= self._num_tickers
        ).squeeze(-1)
        if len(self._valid_starts) == 0:
            raise ValueError(
                f"No window of {num_days} days has {self._num_tickers} tickers with prices "
                "on every day"
            )

    def _get_state_of_day(self, day: int | torch.Tensor, batch_size: torch.Size):
        # Indexing copies, so the stored states stay untouched
        state = cast(
            TensorDict, self.states_per_day[day].apply(lambda value: value[self._ticker_indices])
        )
        if batch_size:
            # Tickers shared by the batch: copy them to every element
            if self._ticker_indices.ndim == 1:
                for key, value in state.items():
                    state[key] = value.expand(batch_size + value.shape).contiguous()
            state.batch_size = batch_size
        return state

    def _step(self, tensordict: TensorDict):
        """Perform the step of the environment."""
        return self._perform_trading_action(tensordict)

    @staticmethod
    def _compute_weights(
        cash: torch.Tensor, num_shares_owned: torch.Tensor, adj_close: torch.Tensor
    ) -> torch.Tensor:
        """Share of portfolio value held in each ETF, then in cash; sums to 1."""
        values = torch.cat([num_shares_owned * adj_close, cash], dim=-1)
        return values / torch.sum(values, dim=-1, keepdim=True)

    def _perform_trading_action(self, tensordict: TensorDict):
        """Perform the trading action."""
        # Check if done, it will be used at the bottom
        done = self._day == self._end_day - 1

        condition = tensordict["is_first_day_of_month"][..., 0:1]  # Keep the last dimension
        tensordict["deposit"] = torch.where(condition, float(self._config.monthly_cash), 0)

        tensordict["cash"] = torch.where(
            condition,
            tensordict["cash"] + float(self._config.monthly_cash),
            tensordict["cash"],
        )

        # Compute portfolio value
        portfolio_value = tensordict["cash"] + torch.sum(
            tensordict["num_shares_owned"] * tensordict["adj_close"],
            dim=-1,
            keepdim=True,
        )

        new_num_shares_owned = tensordict["num_shares_owned"].clone()
        new_cash = tensordict["cash"].clone()

        actions = self._convert_actions(tensordict)["action"]

        # Proportional cost on the traded value, paid from cash on buys and sells
        cost_rate = float(self._config.transaction_cost_bps) / 1e4
        sorted_indices = torch.argsort(actions, dim=-1, descending=False)
        for indices in torch.t(sorted_indices):
            indices = torch.unsqueeze(indices, dim=-1)
            num_shares_owned = torch.gather(tensordict["num_shares_owned"], dim=-1, index=indices)
            price_share = torch.gather(tensordict["adj_close"], dim=-1, index=indices)

            with torch.no_grad():
                min_num_shares_action = -num_shares_owned
                max_num_shares_action = new_cash / (price_share * (1 + cost_rate))

            num_shares_action = torch.clamp(
                input=torch.gather(actions, dim=-1, index=indices),
                min=min_num_shares_action,
                max=max_num_shares_action,
            )

            num_shares_owned += num_shares_action
            new_cash -= price_share * (num_shares_action + cost_rate * num_shares_action.abs())
            new_num_shares_owned.scatter_(dim=-1, index=indices, src=num_shares_owned)

        self._day += 1

        out = TensorDict(
            {
                **self._get_state_of_day(self._day, tensordict.shape),
                "cash": new_cash,
                "num_shares_owned": new_num_shares_owned,
                "deposit": tensordict["deposit"],
            },
            batch_size=tensordict.shape,
            device=self.device,
        )

        # Compute reward
        new_portfolio_value = new_cash + torch.sum(
            new_num_shares_owned * out["adj_close"], dim=-1, keepdim=True
        )
        reward = torch.log(new_portfolio_value / portfolio_value)
        out["weights"] = self._compute_weights(new_cash, new_num_shares_owned, out["adj_close"])

        # Compute new reward
        returns_assets = torch.mean(
            out["adj_close"] / tensordict["adj_close"], dim=-1, keepdim=True
        )
        reward = reward - torch.log(returns_assets)

        out["reward"] = reward

        # Set the done and terminated
        if done:
            out["done"] = torch.ones_like(tensordict["cash"], dtype=torch.bool)
        else:
            out["done"] = torch.zeros_like(tensordict["cash"], dtype=torch.bool)

        return out

    def _reset(self, tensordict: TensorDict | None = None) -> TensorDict:
        del tensordict  # Not used in that function
        if self._episode_length is not None:
            start = torch.randint(
                len(self._valid_starts), (), generator=self.rng, device=self.device
            ).cpu()
            self._start_day = int(self._valid_starts[start])
            self._end_day = self._start_day + self._episode_length
            candidates = torch.nonzero(self._window_tickers[self._start_day]).squeeze(-1)
            draw = torch.randperm(len(candidates), generator=self.rng, device=self.device)
            self._ticker_indices = torch.sort(candidates[draw[: self._num_tickers].cpu()]).values
        elif self._resample_tickers:
            # Sorted, so a pool equal to the draw keeps the pool order
            draw = torch.randperm(self._pool_size, generator=self.rng, device=self.device)
            draw = draw[: self._num_tickers].cpu()
            self._ticker_indices = torch.sort(draw).values
        else:
            self._subset = (self._subset + self._num_elements) % len(self._ticker_subsets)
            elements = torch.arange(self._num_elements) if self.batch_size else torch.tensor(0)
            self._ticker_indices = self._ticker_subsets[
                (self._subset + elements) % len(self._ticker_subsets)
            ]
        self._day = torch.tensor(self._start_day, dtype=torch.int32)
        out = self._get_state_of_day(self._day, self.batch_size)

        if self._config.random_initial_distribution is not None:
            # Random split over the ETFs and cash (+1), then keep the ETF shares
            distribution = (
                torch.rand(
                    self.batch_size + (self._num_tickers + 1,),
                    device=self.device,
                    generator=self.rng,
                )
                * self._config.random_initial_distribution
            )
            distribution = torch.softmax(distribution, dim=-1)[..., :-1]
        else:
            # Even split over the ETFs, plus cash unless the env starts fully invested
            num_slots = self._num_tickers + (0 if self.start_invested else 1)
            distribution = torch.full(
                self.batch_size + (self._num_tickers,), 1 / num_slots, device=self.device
            )
        # Compute the number of shares
        num_shares_owned = distribution * float(self._config.cash) / out["adj_close"]
        # Update the cash amount
        cash = float(self._config.cash) - torch.sum(
            num_shares_owned * out["adj_close"], dim=-1, keepdim=True
        )

        out["cash"] = cash
        out["deposit"] = torch.ones_like(cash) * float(self._config.cash)
        out["num_shares_owned"] = num_shares_owned
        out["weights"] = self._compute_weights(cash, num_shares_owned, out["adj_close"])
        return out

    def _set_seed(self, seed):
        self._seed = seed
        # Own generator, so env draws do not depend on other users of the global RNG
        self.rng = torch.Generator(device=self.device).manual_seed(seed)

    def _make_spec(self):
        # Determine dtypes from the first day's data
        sample_state = self.states_per_day[0]
        state = {
            key: Unbounded(
                shape=self.batch_size + (self._num_tickers,),
                dtype=sample_state[key].dtype,
                device=self.device,
            )
            for key in self.column_names
        }
        self.observation_spec = Composite(
            {
                "cash": Unbounded(
                    shape=self.batch_size + (1,),
                    device=self.device,
                ),
                "deposit": Unbounded(
                    shape=self.batch_size + (1,),
                    device=self.device,
                ),
                "num_shares_owned": Unbounded(
                    shape=self.batch_size + (self._num_tickers,),
                    device=self.device,
                ),
                # Per-ETF weights followed by the cash weight
                "weights": Unbounded(
                    shape=self.batch_size + (self._num_tickers + 1,),
                    device=self.device,
                ),
                **state,
            },
            shape=self.batch_size,
            device=self.device,
        )
        self.state_spec = self.observation_spec.clone()

        self.action_spec = self._get_action_spec()

        self.reward_spec = Unbounded(
            shape=self.batch_size + (1,),
            device=self.device,
        )

    @property
    def num_ticker_subsets(self) -> int:
        """Number of fixed ticker subsets; rollouts of all batch elements cover them."""
        return 1 if self._resample_tickers else len(self._ticker_subsets)

    @property
    def _tickers(self) -> np.ndarray:
        """Tickers the current episode trades, in its first batch element."""
        return self._element_tickers(0)

    def _element_tickers(self, element: int) -> np.ndarray:
        """Tickers one batch element of the current episode trades."""
        indices = self._ticker_indices
        if indices.ndim == 2:
            indices = indices[element]
        return self._pool_tickers[indices.numpy()]

    def process_rollout(self, rollout: TensorDict, element: int = 0) -> pd.DataFrame:
        """Return a DataFrame with the results of one batch element of a rollout."""
        num_steps = rollout.shape[-1]

        dates = self._dates[self._start_day : self._start_day + num_steps]
        tickers = self._element_tickers(element)

        close = rollout["adj_close"].cpu().numpy()[element]
        num_shares_owned = rollout["num_shares_owned"].cpu().numpy()[element]
        actions = rollout["action"].cpu().numpy()[element]

        cash = rollout["cash"].cpu().numpy()[element, :, 0]
        deposit = rollout["deposit"].cpu().numpy()[element, :, 0]

        data = {
            "date": dates,
            "cash": cash,
            "deposit": deposit,
        }
        for i, ticker in enumerate(tickers):
            data[f"action_{ticker}"] = actions[:, i]
            data[f"close_{ticker}"] = close[:, i]
            data[f"num_shares_owned_{ticker}"] = num_shares_owned[:, i]

        df = pd.DataFrame(data)
        df.set_index("date", inplace=True)
        df.index = pd.to_datetime(df.index)
        return df
