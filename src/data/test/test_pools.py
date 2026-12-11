"""Test the assignment of correlation clusters to the train, validation and test
pools."""

import os
import unittest

import pandas as pd

from data.download import store_path
from data.pools import EPISODE_LENGTH, SPLITS, WARMUP_ROWS, assign_pools, covering
from data.universe import load_universe


def prices_from(first_dates: dict[str, str]) -> pd.DataFrame:
    """Daily rows from each ticker's first date to the end of 2026."""
    return pd.concat(
        pd.DataFrame({"date": pd.bdate_range(first, "2026-12-01"), "ticker": ticker})
        for ticker, first in first_dates.items()
    )


class TestAssignPools(unittest.TestCase):
    """Tests for assign_pools."""

    def check_rules(self, etfs: list[dict], prices: pd.DataFrame, pools: dict[str, str]):
        """Each cluster is in one pool, and each ETF covers its pool's split."""
        clusters = pd.DataFrame(etfs).assign(pool=lambda df: df["ticker"].map(pools))
        self.assertEqual(clusters.groupby("cluster")["pool"].nunique().max(), 1)
        self.assertLessEqual(set(pools.values()), set(SPLITS))
        for split in SPLITS:
            in_pool = {ticker for ticker, pool in pools.items() if pool == split}
            self.assertLessEqual(in_pool, covering(prices, split))

    def test_late_listing_never_trains(self):
        etfs = [
            {"ticker": f"T{i}", "group": "G", "cluster": i // 2, "first": first}
            for i, first in enumerate(["2012-01-01"] * 10 + ["2012-01-01", "2017-01-01"] * 5)
        ]
        prices = prices_from({etf["ticker"]: etf["first"] for etf in etfs})
        pools = assign_pools(etfs, prices)
        self.check_rules(etfs, prices, pools)
        # Clusters 0-4 are the only ones eligible for train: 60% of 10 caps at 5
        self.assertEqual({pools[f"T{i}"] for i in range(10)}, {"train"})

    def test_train_needs_warmup_and_one_episode(self):
        """Train needs WARMUP_ROWS + EPISODE_LENGTH + 1 days of prices in the split;
        validation needs the whole split and WARMUP_ROWS days before."""
        days = pd.bdate_range(end=SPLITS["train"][1], periods=WARMUP_ROWS + EPISODE_LENGTH + 1)
        prices = prices_from({"ENOUGH": str(days[0].date()), "SHORT": str(days[1].date())})
        self.assertEqual(covering(prices, "train"), {"ENOUGH"})
        self.assertEqual(covering(prices, "validation"), {"ENOUGH", "SHORT"})
        late = prices_from({"LATE": str(pd.bdate_range(end="2018-09-30", periods=WARMUP_ROWS)[1])})
        self.assertEqual(covering(late, "validation"), set())

    def test_stored_pools_on_real_universe(self):
        etfs = load_universe("etfs_eur")["etfs"]
        path = store_path("etfs_eur")
        prices = pd.read_parquet(path, columns=["date", "ticker"]) if os.path.exists(path) else None
        if prices is None or prices["ticker"].nunique() < len(etfs):
            self.skipTest("needs the full etfs_eur price store")
        stored = {etf["ticker"]: etf["pool"] for etf in etfs}
        self.check_rules(etfs, prices, stored)
        self.assertEqual(assign_pools(etfs, prices), stored)


if __name__ == "__main__":
    unittest.main()
