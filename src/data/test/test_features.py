"""Unit tests for src/data/features.py."""

import numpy as np
import pandas as pd
import pytest

from data.download import fill_missing_days
from data.features import FeatureGenerator


def _create_test_data() -> pd.DataFrame:
    """Create test data."""
    dates = pd.date_range("2020-01-01", "2020-01-10")
    data = pd.DataFrame(
        {
            "close": [100, 102, 101, 103, 102, 104, 103, 105, 104, 106],
            # Differs from close: a dividend on day 5 drops close but not adj_close.
            "adj_close": [98, 100, 99, 101, 102, 104, 103, 105, 104, 106],
            "date": dates,
            "ticker": "AAPL",
        }
    )
    return data


def test_feature_parsing() -> None:
    """Test the feature name parsing."""
    generator = FeatureGenerator()

    # Test log return parsing
    func_name, params = generator._parse_feature("log_return_8")
    assert func_name == "log_return"
    assert params == {"shift": 8}

    # Test simple return parsing
    func_name, params = generator._parse_feature("return_5")
    assert func_name == "return"
    assert params == {"shift": 5}

    # Test invalid feature name
    with pytest.raises(ValueError, match="Unknown feature pattern"):
        generator._parse_feature("invalid_feature_name")


@pytest.mark.parametrize("feature_name", ["log_return_0", "return_0", "volatility_0"])
def test_zero_shift_rejected(feature_name: str) -> None:
    """Test that a shift of 0 (a constant feature) is rejected."""
    generator = FeatureGenerator()
    with pytest.raises(ValueError, match="Shift must be positive"):
        generator._parse_feature(feature_name)


def test_feature_generation() -> None:
    """Test the feature generation."""
    generator = FeatureGenerator()

    data = _create_test_data()

    # Test feature generation
    features = generator.generate_features(data, ["log_return_1", "return_2"])

    assert "log_return_1" in features.columns
    assert "return_2" in features.columns
    assert len(features) == len(data)

    # Features use adj_close, not close
    assert not data["close"].equals(data["adj_close"])
    assert not np.allclose(
        features["log_return_1"].values[1:],
        np.log(data["close"] / data["close"].shift(1)).values[1:],
    )

    # Test log return values
    expected_log_return = np.log(data["adj_close"] / data["adj_close"].shift(1))
    np.testing.assert_array_equal(features["log_return_1"].values, expected_log_return)

    # Test return values
    expected_return = (data["adj_close"] / data["adj_close"].shift(2)) - 1
    np.testing.assert_array_equal(features["return_2"].values, expected_return)


def test_invalid_feature() -> None:
    """Test handling of invalid feature names."""
    generator = FeatureGenerator()
    data = _create_test_data()

    with pytest.raises(ValueError, match="Unknown feature pattern"):
        generator.generate_features(data, ["invalid_feature"])


def test_missing_price_column() -> None:
    """Test handling of missing price column."""
    generator = FeatureGenerator()
    data = _create_test_data()

    # Rename the adj_close column
    data.rename(columns={"adj_close": "wrong_column"}, inplace=True)
    with pytest.raises(KeyError):
        generator.generate_features(data, ["log_return_1"])


def test_volatility() -> None:
    """Volatility is the rolling std of daily log returns of adj_close."""
    data = _create_test_data()
    features = FeatureGenerator().generate_features(data, ["volatility_3"])
    log_returns = np.log(data["adj_close"] / data["adj_close"].shift(1))
    expected = log_returns.rolling(3).std()
    np.testing.assert_allclose(features["volatility_3"].values, expected.values)
    assert features["volatility_3"].isna().sum() == 3  # One for the return, two for the window


def _random_walk(n: int = 200) -> pd.DataFrame:
    """Create a geometric random walk long enough for the 60-day EWMA warm-up."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({"adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))})


@pytest.mark.parametrize(("start", "end"), [(0, 1), (1, 5), (5, 21), (21, 63)])
def test_scaled_return(start: int, end: int) -> None:
    """Scaled return is seg(a, b) / (sigma_t * sqrt(b - a)) on log adj_close."""
    data = _random_walk()
    name = f"scaled_return_{start}_{end}"
    features = FeatureGenerator().generate_features(data.copy(), [name])

    log_prices = np.log(data["adj_close"])
    sigma = log_prices.diff().ewm(span=60, min_periods=60).std()
    expected = (log_prices.shift(start) - log_prices.shift(end)) / (sigma * np.sqrt(end - start))
    np.testing.assert_allclose(features[name].values, expected.clip(-5, 5).values)
    assert features[name].first_valid_index() == max(60, end)


def test_scaled_return_clipped() -> None:
    """A jump far beyond recent volatility is clipped to +5 and -5."""
    data = _random_walk()
    data.loc[150:, "adj_close"] *= 2
    data.loc[160:, "adj_close"] /= 4
    features = FeatureGenerator().generate_features(data, ["scaled_return_0_1"])
    assert features.loc[150, "scaled_return_0_1"] == 5
    assert features.loc[160, "scaled_return_0_1"] == -5
    assert features["scaled_return_0_1"].abs().max() == 5


@pytest.mark.parametrize("feature_name", ["scaled_return_5_5", "scaled_return_5_1"])
def test_scaled_return_empty_segment_rejected(feature_name: str) -> None:
    """Test that a segment whose start is not before its end is rejected."""
    with pytest.raises(ValueError, match="Segment start must be before its end"):
        FeatureGenerator()._parse_feature(feature_name)


def test_scaled_return_no_look_ahead() -> None:
    """The value at t is the same whether or not data after t is available."""
    data = _random_walk()
    names = ["scaled_return_0_1", "scaled_return_1_5", "scaled_return_21_63"]
    full = FeatureGenerator().generate_features(data.copy(), names)
    for t in [70, 100, 150, 199]:
        truncated = FeatureGenerator().generate_features(data.iloc[: t + 1].copy(), names)
        assert full.loc[t, names].notna().all()
        np.testing.assert_allclose(truncated.loc[t, names], full.loc[t, names])


def _ohlc_walk(n: int = 400) -> pd.DataFrame:
    """Random walk with an open, high and low around each close."""
    data = _random_walk(n)
    rng = np.random.default_rng(1)
    data["open"] = data["adj_close"] * np.exp(rng.normal(0, 0.005, n))
    spread = np.exp(np.abs(rng.normal(0, 0.005, n)))
    data["high"] = data[["open", "adj_close"]].max(axis=1) * spread
    data["low"] = data[["open", "adj_close"]].min(axis=1) / spread
    return data


def test_drawdown() -> None:
    """Drawdown is (p_t - max p over the window) / (sigma_t sqrt(252)), 0 at a high."""
    data = _ohlc_walk()
    features = FeatureGenerator().generate_features(data.copy(), ["drawdown_252"])
    log_prices = np.log(data["adj_close"])
    sigma = log_prices.diff().ewm(span=60, min_periods=60).std()
    expected = (log_prices - log_prices.rolling(252).max()) / (sigma * np.sqrt(252))
    np.testing.assert_allclose(features["drawdown_252"].values, expected.values)
    assert features["drawdown_252"].first_valid_index() == 251
    assert (features["drawdown_252"].dropna() <= 0).all()


def test_garman_klass_ratio() -> None:
    """The ratio is log(sqrt(EWMA_21 of the Garman-Klass variance) / sigma_t)."""
    data = _ohlc_walk()
    features = FeatureGenerator().generate_features(data.copy(), ["garman_klass_ratio"])
    log_prices = np.log(data["adj_close"])
    sigma = log_prices.diff().ewm(span=60, min_periods=60).std()
    variance = (
        0.5 * np.log(data["high"] / data["low"]) ** 2
        - (2 * np.log(2) - 1) * np.log(data["adj_close"] / data["open"]) ** 2
    )
    expected = np.log(np.sqrt(variance.ewm(span=21).mean()) / sigma)
    np.testing.assert_allclose(features["garman_klass_ratio"].values, expected.values)
    assert np.isfinite(features["garman_klass_ratio"].iloc[60:]).all()


def test_drawdown_and_garman_klass_no_look_ahead() -> None:
    """The value at t is the same whether or not data after t is available."""
    data = _ohlc_walk()
    names = ["drawdown_252", "garman_klass_ratio"]
    full = FeatureGenerator().generate_features(data.copy(), names)
    for t in [260, 300, 399]:
        truncated = FeatureGenerator().generate_features(data.iloc[: t + 1].copy(), names)
        assert full.loc[t, names].notna().all()
        np.testing.assert_allclose(truncated.loc[t, names], full.loc[t, names])


def test_beta_and_corr_to_equal_weight() -> None:
    """beta_ew and corr_ew are rolling beta and correlation to the pool's equal
    weight."""
    rng = np.random.default_rng(2)
    dates = pd.date_range("2020-01-01", periods=150)
    frames = [
        pd.DataFrame(
            {"date": dates, "adj_close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 150)))}
        )
        for _ in range(3)
    ]
    # A ticker listed later only enters the equal weight from its listing
    frames[2] = frames[2].iloc[50:].reset_index(drop=True)
    equal_weight = FeatureGenerator.equal_weight_returns(frames)
    returns = pd.concat(
        [np.log(f.set_index("date")["adj_close"]).diff() for f in frames], axis=1, keys=range(3)
    )
    pd.testing.assert_series_equal(equal_weight, returns.mean(axis=1), check_names=False)

    names = ["beta_ew_21", "corr_ew_21"]
    late = FeatureGenerator(equal_weight).generate_features(frames[2].copy(), names)
    r, e = returns[2].iloc[50:].to_numpy(), equal_weight.iloc[50:].to_numpy()
    window = slice(len(r) - 21, len(r))
    expected_beta = np.cov(r[window], e[window])[0, 1] / np.var(e[window], ddof=1)
    np.testing.assert_allclose(late["beta_ew_21"].iloc[-1], expected_beta)
    np.testing.assert_allclose(late["corr_ew_21"].iloc[-1], np.corrcoef(r[window], e[window])[0, 1])
    assert late[names].first_valid_index() == 21  # 21 returns after the listing day

    with pytest.raises(ValueError, match="equal-weight returns"):
        FeatureGenerator().generate_features(frames[0].copy(), names)


def test_stale() -> None:
    """Stale is 1.0 on zero-volume, high == low and forward-filled days, else 0.0."""
    prices = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
            ).repeat([2, 1, 2, 2, 2]),
            # OTHER quotes on 2024-01-02, so TICK gets a filled day there
            "ticker": ["TICK", "OTHER", "OTHER", "TICK", "OTHER", "TICK", "OTHER", "TICK", "OTHER"],
            "open": 10.0,
            "high": [11.0, 1.0, 1.0, 11.0, 1.0, 10.0, 1.0, 11.0, 1.0],
            "low": [9.0, 0.5, 0.5, 9.0, 0.5, 10.0, 0.5, 9.0, 0.5],
            "close": 10.0,
            "adj_close": 10.0,
            "volume": [100.0, 1.0, 1.0, 0.0, 1.0, 100.0, 1.0, 100.0, 1.0],
        }
    )
    tick = fill_missing_days(prices).query("ticker == 'TICK'").reset_index(drop=True)
    assert tick["filled"].tolist() == [False, True, False, False, False]

    features = FeatureGenerator().generate_features(tick, ["stale"])

    # normal, filled, volume 0, high == low, normal
    assert features["stale"].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]
    assert features["stale"].dtype == float
