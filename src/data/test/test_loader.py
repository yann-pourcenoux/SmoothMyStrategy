"""Module to test the functions used in data loading."""

import tempfile
import unittest

import pandas as pd
import pydantic

from config.data import DataLoaderConfigSchema
from data.download import fill_missing_days, store_path
from data.loader import load_data


class TestDataLoading(unittest.TestCase):
    """Class to test the functions used in data loading."""

    def test_loads_configured_tickers_from_store(self):
        """Each configured ticker comes back as its own frame, without the filled
        flag."""
        prices = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02", "2024-01-02", "2024-01-03"]),
                "ticker": ["SXR8.DE", "EUNK.DE", "SXR8.DE"],
                **{c: [1.0, 2.0, 3.0] for c in ["open", "high", "low", "close", "adj_close"]},
                "volume": [10.0, 20.0, 30.0],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            fill_missing_days(prices).to_parquet(store_path("etfs_eur", directory), index=False)
            config = DataLoaderConfigSchema(tickers=["SXR8.DE", "EUNK.DE"])

            frames = list(load_data(config, data_path=directory))

        self.assertEqual([f["ticker"].iloc[0] for f in frames], ["EUNK.DE", "SXR8.DE"])
        self.assertNotIn("filled", frames[0].columns)
        self.assertEqual(len(frames[1]), 2)

    def test_scales_open_high_low_to_adj_close(self):
        """Open, high and low get the adj_close / close ratio; close itself is kept."""
        prices = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
                "ticker": "SXR8.DE",
                "open": [10.0, 20.0, 1.0],
                "high": [12.0, 24.0, 2.0],
                "low": [8.0, 16.0, 0.5],
                # Day 2 is before a dividend: adj_close is half of close
                "close": [10.0, 20.0, 0.0],
                "adj_close": [10.0, 10.0, 0.0],
                "volume": 1.0,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            fill_missing_days(prices).to_parquet(store_path("etfs_eur", directory), index=False)
            config = DataLoaderConfigSchema(tickers=["SXR8.DE"])

            (frame,) = load_data(config, data_path=directory)

        self.assertEqual(frame["open"].tolist(), [10.0, 10.0, 1.0])
        self.assertEqual(frame["high"].tolist(), [12.0, 12.0, 2.0])
        self.assertEqual(frame["low"].tolist(), [8.0, 8.0, 0.5])
        self.assertEqual(frame["close"].tolist(), [10.0, 20.0, 0.0])

    def test_missing_store_explains_how_to_download(self):
        """Loading before downloading points to run_download."""
        with tempfile.TemporaryDirectory() as directory:
            config = DataLoaderConfigSchema(tickers=["SXR8.DE"])
            with self.assertRaisesRegex(FileNotFoundError, "run_download"):
                list(load_data(config, data_path=directory))

    def test_config_rejects_ticker_outside_universe(self):
        """A ticker not in the universe file fails config validation."""
        with self.assertRaises(pydantic.ValidationError):
            DataLoaderConfigSchema(tickers=["AAPL"])
