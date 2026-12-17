"""Module that contains the functions to add features to the data."""

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


class FeatureGenerator:
    """Generates features from price data based on feature names.

    This class handles both parsing feature names and generating the corresponding
    features from price data. Feature names encode both the type of feature and its
    parameters (e.g., 'log_return_8' for an 8-period log return).
    """

    FEATURE_PATTERNS = {
        r"^log_return_(\d+)$": ("log_return", ["shift"]),
        r"^return_(\d+)$": ("return", ["shift"]),
        r"^volatility_(\d+)$": ("volatility", ["shift"]),
        r"^scaled_return_(\d+)_(\d+)$": ("scaled_return", ["start", "end"]),
        r"^stale$": ("stale", []),
        r"^drawdown_(\d+)$": ("drawdown", ["window"]),
        r"^garman_klass_ratio$": ("garman_klass_ratio", []),
        r"^beta_ew_(\d+)$": ("beta_ew", ["window"]),
        r"^corr_ew_(\d+)$": ("corr_ew", ["window"]),
        # Add more patterns as needed
    }

    def __init__(self, equal_weight: pd.Series | None = None):
        """Initialize the feature generator with available feature functions.

        Args:
            equal_weight: Daily log return of the pool's equal-weight portfolio, indexed
                by date (see equal_weight_returns). Needed by beta_ew and corr_ew.
        """
        self._equal_weight = equal_weight
        self.feature_functions: dict[str, Callable] = {
            "log_return": self._generate_log_return,
            "return": self._generate_return,
            "volatility": self._generate_volatility,
            "scaled_return": self._generate_scaled_return,
            "stale": self._generate_stale,
            "drawdown": self._generate_drawdown,
            "garman_klass_ratio": self._generate_garman_klass_ratio,
            "beta_ew": self._generate_beta_ew,
            "corr_ew": self._generate_corr_ew,
            # Add more feature functions as needed
        }

    def _parse_feature(self, feature_name: str) -> tuple[str, dict[str, Any]]:
        """Parse a feature name into function name and parameters.

        Args:
            feature_name: Name of the feature (e.g., 'log_return_8')

        Returns:
            Tuple containing:
                - function name (str)
                - dictionary of parameters

        Raises:
            ValueError: If feature name doesn't match any known pattern, if the
                shift is 0 (the feature would be constant), or if a segment start
                is not before its end
        """
        for pattern, (func_name, param_names) in self.FEATURE_PATTERNS.items():
            match = re.match(pattern, feature_name)
            if match:
                params = [int(x) for x in match.groups()]
                if "shift" in param_names and params[param_names.index("shift")] == 0:
                    raise ValueError(f"Shift must be positive, got 0: {feature_name}")
                if "start" in param_names and params[0] >= params[1]:
                    raise ValueError(f"Segment start must be before its end: {feature_name}")
                return func_name, dict(zip(param_names, params))

        raise ValueError(f"Unknown feature pattern: {feature_name}")

    def _generate_log_return(self, data: pd.DataFrame, shift: int) -> pd.Series:
        """Generate log return feature with specified shift.

        Args:
            data: DataFrame containing price data
            shift: Number of periods to shift

        Returns:
            Series containing the log returns
        """
        prices = data["adj_close"]
        return np.log(prices / prices.shift(shift))

    def _generate_return(self, data: pd.DataFrame, shift: int) -> pd.Series:
        """Generate simple return feature with specified shift.

        Args:
            data: DataFrame containing price data
            shift: Number of periods to shift

        Returns:
            Series containing the returns
        """
        prices = data["adj_close"]
        return (prices / prices.shift(shift)) - 1

    def _generate_volatility(self, data: pd.DataFrame, shift: int) -> pd.Series:
        """Generate the rolling standard deviation of daily log returns.

        Args:
            data: DataFrame containing price data
            shift: Number of daily returns in the window

        Returns:
            Series containing the daily volatility (not annualised)
        """
        return self._generate_log_return(data, 1).rolling(shift).std()

    def _generate_scaled_return(self, data: pd.DataFrame, start: int, end: int) -> pd.Series:
        """Generate a volatility-scaled log return over a past segment.

        The segment return p_(t-start) - p_(t-end), with p the log adj_close, is
        divided by sigma_t * sqrt(end - start) and clipped to [-5, 5]. sigma_t is the
        EWMA std (span 60, at least 60 returns) of daily log returns up to t.

        Args:
            data: DataFrame containing price data
            start: Lag in days of the recent edge of the segment (0 is today)
            end: Lag in days of the older edge of the segment, greater than start

        Returns:
            Series containing the scaled segment returns
        """
        segment = self._generate_log_return(data, end - start).shift(start)
        return (segment / (self._ewma_volatility(data) * np.sqrt(end - start))).clip(-5, 5)

    def _ewma_volatility(self, data: pd.DataFrame) -> pd.Series:
        """EWMA std (span 60, at least 60 returns) of daily log returns up to t."""
        return self._generate_log_return(data, 1).ewm(span=60, min_periods=60).std()

    def _generate_drawdown(self, data: pd.DataFrame, window: int) -> pd.Series:
        """Generate the volatility-scaled drawdown from the high of the last days.

        (p_t - max of p over the last ``window`` days, today included) / (sigma_t *
        sqrt(252)), with p the log adj_close and sigma_t as in scaled_return. It is 0 at
        a new high and negative below it.

        Args:
            data: DataFrame containing price data
            window: Number of days, today included, the high is taken over

        Returns:
            Series containing the scaled drawdowns
        """
        log_price = np.log(data["adj_close"])
        drawdown = log_price - log_price.rolling(window).max()
        return drawdown / (self._ewma_volatility(data) * np.sqrt(252))

    def _generate_garman_klass_ratio(self, data: pd.DataFrame) -> pd.Series:
        """Generate the log ratio of range-based to close-to-close volatility.

        The Garman-Klass daily variance 0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2 is
        averaged by an EWMA of span 21; the ratio is its square root over sigma_t of
        scaled_return. High, low and open are on adj_close's adjusted basis (loader).

        Args:
            data: DataFrame containing price data

        Returns:
            Series containing the log volatility ratios; NaN where either is 0
        """
        garman_klass = 0.5 * np.log(data["high"] / data["low"]) ** 2 - (2 * np.log(2) - 1) * (
            np.log(data["adj_close"] / data["open"]) ** 2
        )
        ratio = np.sqrt(garman_klass.ewm(span=21).mean()) / self._ewma_volatility(data)
        # A volatility of 0 (long stale runs) gives log 0 or a division by 0
        return np.log(ratio).replace([np.inf, -np.inf], np.nan)

    def _generate_stale(self, data: pd.DataFrame) -> pd.Series:
        """Flag days whose quote did not move: no volume, or high equal to low.

        Forward-filled no-quote days are covered: the store sets their volume to 0.

        Args:
            data: DataFrame containing price data

        Returns:
            Series of 1.0 on stale days, else 0.0
        """
        return ((data["volume"] == 0) | (data["high"] == data["low"])).astype(float)

    @staticmethod
    def equal_weight_returns(frames: list[pd.DataFrame]) -> pd.Series:
        """Return the mean daily log return across the tickers' frames on each date.

        Args:
            frames: One DataFrame per ticker, with date and adj_close columns

        Returns:
            Series indexed by date
        """
        returns = [
            pd.Series(np.log(frame["adj_close"]).diff().to_numpy(), index=frame["date"])
            for frame in frames
        ]
        return pd.concat(returns, axis=1).mean(axis=1)

    def _returns_and_equal_weight(self, data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Daily log returns of the ticker and of the pool's equal weight, aligned."""
        if self._equal_weight is None:
            raise ValueError("beta_ew and corr_ew need the pool's equal-weight returns")
        equal_weight = self._equal_weight.reindex(data["date"]).to_numpy()
        return self._generate_log_return(data, 1), pd.Series(equal_weight, index=data.index)

    def _generate_beta_ew(self, data: pd.DataFrame, window: int) -> pd.Series:
        """Generate the rolling beta of the ticker to the pool's equal weight.

        Args:
            data: DataFrame containing price data
            window: Number of daily returns in the window

        Returns:
            Series containing cov(r, r_EW) / var(r_EW) over the window
        """
        returns, equal_weight = self._returns_and_equal_weight(data)
        return returns.rolling(window).cov(equal_weight) / equal_weight.rolling(window).var()

    def _generate_corr_ew(self, data: pd.DataFrame, window: int) -> pd.Series:
        """Generate the rolling correlation of the ticker with the pool's equal weight.

        Args:
            data: DataFrame containing price data
            window: Number of daily returns in the window

        Returns:
            Series containing corr(r, r_EW) over the window
        """
        returns, equal_weight = self._returns_and_equal_weight(data)
        return returns.rolling(window).corr(equal_weight)

    def generate_features(self, data: pd.DataFrame, feature_names: list[str]) -> pd.DataFrame:
        """Generate all specified features from the input data.

        Args:
            data: DataFrame containing price data
            feature_names: List of feature names to generate

        Returns:
            DataFrame containing all generated features

        Raises:
            ValueError: If an unknown feature is requested
        """
        for feature_name in feature_names:
            # xs_<feature> stores <feature> under its own name; the env z-scores it
            # across the episode's ETFs (environment.utils.cross_sectional_zscore)
            func_name, params = self._parse_feature(feature_name.removeprefix("xs_"))
            if func_name not in self.feature_functions:
                raise ValueError(f"Unknown feature function: {func_name}")

            feature = self.feature_functions[func_name](data, **params)
            data[feature_name] = feature

        return data
