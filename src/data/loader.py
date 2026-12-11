"""Data Loader module."""

import os
from collections.abc import Iterable

import pandas as pd

from config.data import DataLoaderConfigSchema
from data.constants import DATASET_PATH
from data.download import store_path


def load_data(
    config: DataLoaderConfigSchema, data_path: str = DATASET_PATH
) -> Iterable[pd.DataFrame]:
    """Load the prices of the configured tickers from the universe's price store.

    Args:
        config (DataLoaderConfigSchema): configuration for DataLoader.
        data_path (str): Directory of the price store.

    Raises:
        FileNotFoundError: If the universe has not been downloaded.
        ValueError: If a configured ticker is missing from the store.

    Returns:
        Iterable[pd.DataFrame]: one pd.DataFrame per ticker, in config order, with columns
            date, open, high, low, close, adj_close, volume and ticker. Open, high and
            low are scaled by adj_close / close.
    """
    path = store_path(config.universe, data_path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `run_download --universe {config.universe}`."
        )

    prices = pd.read_parquet(path, filters=[("ticker", "in", config.tickers)])
    missing = sorted(set(config.tickers) - set(prices["ticker"]))
    if missing:
        raise ValueError(f"No stored prices for {missing}. Run `run_download --tickers ...`.")

    prices = prices.drop(columns="filled")
    # Put open, high and low on the same dividend-adjusted basis as adj_close
    ratio = (prices["adj_close"] / prices["close"]).where(prices["close"] != 0, 1.0)
    prices[["open", "high", "low"]] = prices[["open", "high", "low"]].mul(ratio, axis=0)
    for ticker in config.tickers:
        yield prices[prices["ticker"] == ticker].reset_index(drop=True)
