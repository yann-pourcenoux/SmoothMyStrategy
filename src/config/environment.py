"""Module that contains the config classes for the supported environments."""

import pydantic


@pydantic.dataclasses.dataclass
class EnvironmentConfigSchema:
    """Configuration schema for the environment.

    Attributes:
        _target_: Factory Hydra calls to build the environment.
        env_class: Environment to build. "environment.signal_action.SignalActionEnv"
            is the flexible env (buys and sells freely).
            "environment.weight_action.WeightActionEnv" is the DCA env (spends a
            fraction of available cash per ETF each step, buy-only by design).
        batch_size: Number of parallel environments, or None for unbatched.
        cash: Initial capital, split across the ETFs (and cash, see
            random_initial_distribution) at reset.
        monthly_cash: Monthly deposit, added to cash at the start of each month.
            Applies to every env; set it to model dollar-cost averaging.
        random_initial_distribution: Scale of the random initial split of the capital
            over the ETFs and cash. None splits it evenly over the ETFs only, fully
            invested; the DCA env keeps an equal cash share (start_invested).
        start_date: First date of the episode.
        end_date: Last date of the episode.
        transaction_cost_bps: Cost of a trade in basis points of the traded value,
            paid from cash on buys and sells. The reward benchmark pays none.
        num_tickers_per_episode: Number of tickers an episode trades, drawn from the
            training pool. The pool must hold at least this many tickers. Evaluation
            uses min(this, pool size).
        episode_length: Training only: steps per episode, in a window of the period
            starting at a random day, trading tickers with prices over that whole window.
            None runs episodes over the whole period, whose tickers must have prices
            on every date.
        num_ticker_subsets: Evaluation only: number of fixed ticker subsets, the same in
            every run, each evaluated once.
    """

    _target_: str = "environment.utils.create_env"
    env_class: str = "environment.signal_action.SignalActionEnv"
    batch_size: int | None = 1
    cash: float | str = 1e6
    monthly_cash: float | str = 0.0
    random_initial_distribution: float | None = None
    start_date: str | None = None
    end_date: str | None = None
    num_tickers_per_episode: int = 10
    num_ticker_subsets: int = 16
    episode_length: int | None = None
    # Free trades while a first baseline is established; set e.g. 10 for realistic runs
    transaction_cost_bps: float = 0.0
