"""Test the download module."""

import json
import os
import tempfile
import unittest

import pandas as pd

from data.download import (
    fill_missing_days,
    manifest_path,
    revised_tickers,
    store_path,
    update_store,
)


def _prices(ticker: str, dates: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "ticker": ticker,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "adj_close": closes,
            "volume": [100.0] * len(closes),
        }
    )


class TestFillMissingDays(unittest.TestCase):
    """Tests for fill_missing_days."""

    def test_gap_is_forward_filled_with_zero_volume(self):
        """A day quoted for one ticker only is added to the other with the previous
        prices."""
        a = _prices("A", ["2024-01-02", "2024-01-03", "2024-01-04"], [10.0, 11.0, 12.0])
        b = _prices("B", ["2024-01-02", "2024-01-04"], [20.0, 22.0])

        filled = fill_missing_days(pd.concat([a, b]))
        filled_b = filled[filled["ticker"] == "B"]

        self.assertEqual(filled_b["date"].tolist(), a["date"].tolist())
        self.assertEqual(filled_b["close"].tolist(), [20.0, 20.0, 22.0])
        self.assertEqual(filled_b["volume"].tolist(), [100.0, 0.0, 100.0])
        self.assertEqual(filled_b["filled"].tolist(), [False, True, False])
        self.assertFalse(filled[filled["ticker"] == "A"]["filled"].any())

    def test_no_rows_outside_ticker_history(self):
        """Days before a ticker's first quote or after its last quote are not added."""
        a = _prices("A", ["2024-01-02", "2024-01-03", "2024-01-04"], [10.0, 11.0, 12.0])
        b = _prices("B", ["2024-01-03"], [20.0])

        filled = fill_missing_days(pd.concat([a, b]))

        self.assertEqual(
            filled[filled["ticker"] == "B"]["date"].tolist(), [pd.Timestamp("2024-01-03")]
        )


class TestRevisedTickers(unittest.TestCase):
    """Tests for revised_tickers."""

    def test_detects_changed_adjusted_close_on_overlap(self):
        """Only tickers whose adjusted close changed on shared days are reported."""
        stored = pd.concat(
            [_prices("A", ["2024-01-02"], [10.0]), _prices("B", ["2024-01-02"], [20.0])]
        )
        fresh = pd.concat(
            [
                _prices("A", ["2024-01-02", "2024-01-03"], [10.0, 11.0]),
                _prices("B", ["2024-01-02", "2024-01-03"], [19.5, 21.0]),
            ]
        )

        self.assertEqual(revised_tickers(stored, fresh), ["B"])


class TestUpdateStore(unittest.TestCase):
    """Download a real ticker from Yahoo Finance (needs network)."""

    def test_full_then_incremental(self):
        """A first run stores the history; a second run keeps it and only appends."""
        ticker = "SXR8.DE"
        with tempfile.TemporaryDirectory() as directory:
            first = update_store("etfs_eur", [ticker], data_path=directory)
            self.assertTrue(os.path.exists(store_path("etfs_eur", directory)))
            self.assertEqual(first["ticker"].unique().tolist(), [ticker])
            self.assertLess(first["date"].min(), pd.Timestamp("2011-01-01"))

            second = update_store("etfs_eur", [ticker], data_path=directory)
            self.assertGreaterEqual(len(second), len(first))
            self.assertEqual(second["date"].min(), first["date"].min())
            self.assertFalse(second.duplicated(["date", "ticker"]).any())

            with open(manifest_path("etfs_eur", directory), encoding="utf-8") as file:
                manifest = json.load(file)
            self.assertEqual(list(manifest["tickers"]), [ticker])

    def test_rejects_ticker_outside_universe(self):
        """Tickers not listed in the universe file are refused before any download."""
        with self.assertRaises(ValueError):
            update_store("etfs_eur", ["AAPL"], data_path="unused")
