"""Module that contains the tests for the data preprocessing."""

import unittest

import pandas as pd

from data.preprocessing import fill_missing_days


def _ticker_df(ticker: str, dates: list[str], closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "adj_close": closes,
            "volume": [100] * len(closes),
            "ticker": ticker,
        }
    )


class TestFillMissingDays(unittest.TestCase):
    """Tests for fill_missing_days."""

    def test_gap_is_forward_filled_with_zero_volume(self):
        """A day quoted for one ticker only is added to the other with the previous
        prices."""
        a = _ticker_df("A", ["2024-01-02", "2024-01-03", "2024-01-04"], [10.0, 11.0, 12.0])
        b = _ticker_df("B", ["2024-01-02", "2024-01-04"], [20.0, 22.0])

        filled_a, filled_b = fill_missing_days([a, b])

        pd.testing.assert_frame_equal(filled_a, a)
        self.assertEqual(filled_b["date"].tolist(), a["date"].tolist())
        self.assertEqual(filled_b["close"].tolist(), [20.0, 20.0, 22.0])
        self.assertEqual(filled_b["volume"].tolist(), [100, 0, 100])
        self.assertEqual(filled_b["ticker"].tolist(), ["B", "B", "B"])

    def test_no_rows_outside_ticker_history(self):
        """Days before a ticker's first quote or after its last quote are not added."""
        a = _ticker_df("A", ["2024-01-02", "2024-01-03", "2024-01-04"], [10.0, 11.0, 12.0])
        b = _ticker_df("B", ["2024-01-03"], [20.0])

        _, filled_b = fill_missing_days([a, b])

        self.assertEqual(filled_b["date"].tolist(), [pd.Timestamp("2024-01-03")])
