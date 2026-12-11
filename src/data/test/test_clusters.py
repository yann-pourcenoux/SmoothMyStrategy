"""Test the correlation clustering of ETFs."""

import unittest

import numpy as np
import pandas as pd

from data.clusters import correlation_clusters


class TestCorrelationClusters(unittest.TestCase):
    """Tests for correlation_clusters."""

    def test_near_duplicates_grouped_unrelated_separate(self):
        rng = np.random.default_rng(0)
        dates = pd.bdate_range("2010-01-01", "2018-06-30")
        base = rng.normal(0, 0.01, len(dates))
        returns = {
            "A": base,
            "B": base + rng.normal(0, 0.001, len(dates)),
            "C": rng.normal(0, 0.01, len(dates)),
        }
        prices = pd.concat(
            pd.DataFrame(
                {"date": dates, "ticker": t, "adj_close": np.exp(np.cumsum(r)), "filled": False}
            )
            for t, r in returns.items()
        )
        self.assertEqual(correlation_clusters(prices, ["C", "A", "B"]), {"C": 0, "A": 1, "B": 1})


if __name__ == "__main__":
    unittest.main()
