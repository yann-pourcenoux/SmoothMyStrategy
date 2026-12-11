"""ETF pools: the ETFs each time split (train, validation, test) trades.

Run `uv run python -m data.pools` to recompute the `pool` field of every ETF in
`src/data/universes/etfs_eur.yaml` from the price store, after `data.clusters` since
whole clusters go to one pool. Configs read a pool with
`${universe_pool:etfs_eur,train}`.
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from config.run import SPLITS
from data.clusters import write_etf_field
from data.download import store_path
from data.universe import load_universe

SEED = 0
TRAIN_FRACTION = 0.6
# Days of prices needed before a split starts to compute the features: the baselines'
# log_return_252 and the planned 12-month segment returns.
WARMUP_ROWS = 252
# episode_length of the training env in src/cfg/train_multi_etf.yaml
EPISODE_LENGTH = 504


def covering(prices: pd.DataFrame, split: str) -> set[str]:
    """Return the tickers whose prices cover the split's episodes.

    Training episodes are windows of EPISODE_LENGTH steps, so a ticker covers train with
    WARMUP_ROWS + EPISODE_LENGTH + 1 days of prices inside the split. Evaluation
    episodes span the whole split, so a ticker covers validation or test with prices
    over the whole split and WARMUP_ROWS days before.

    Args:
        prices (pd.DataFrame): Long format with columns `date` and `ticker`.
        split (str): Name of a split in SPLITS.
    """
    first, last = SPLITS[split]
    if split == "train":
        inside = prices[(prices["date"] >= first) & (prices["date"] <= last)]
        rows = inside.groupby("ticker").size()
        return set(rows[rows > WARMUP_ROWS + EPISODE_LENGTH].index)
    before = prices[prices["date"] < first].groupby("ticker").size()
    tickers = set(before[before >= WARMUP_ROWS].index)
    if last is not None:
        last_dates = prices.groupby("ticker")["date"].max()
        tickers &= set(last_dates[last_dates >= last].index)
    return tickers


def assign_pools(etfs: list[dict], prices: pd.DataFrame) -> dict[str, str]:
    """Assign every correlation cluster to the train, validation or test pool.

    A cluster is eligible for a pool when all its ETFs cover the pool's split, so no ETF
    is left out. Per group (the group of a cluster's first ETF), shuffled with SEED, train
    takes up to TRAIN_FRACTION of the eligible clusters; validation takes half of the rest
    among the eligible ones; test takes the remainder. So 60/20/20 when every cluster is
    eligible everywhere.

    Args:
        etfs (list[dict]): ETFs of a universe, with `ticker`, `group` and `cluster`.
        prices (pd.DataFrame): Long format with columns `date` and `ticker`.

    Returns:
        dict[str, str]: Pool of each ticker.
    """
    covers = {split: covering(prices, split) for split in SPLITS}
    members: defaultdict[int, list[str]] = defaultdict(list)
    groups: dict[int, str] = {}
    for etf in etfs:
        members[etf["cluster"]].append(etf["ticker"])
        groups.setdefault(etf["cluster"], etf["group"])

    def eligible(cluster: int, split: str) -> bool:
        return covers[split].issuperset(members[cluster])

    rng = np.random.default_rng(SEED)
    pool_of = {}
    for group in sorted(set(groups.values())):
        clusters = rng.permutation(sorted(c for c, g in groups.items() if g == group)).tolist()
        train = [c for c in clusters if eligible(c, "train")]
        train = train[: round(TRAIN_FRACTION * len(clusters))]
        rest = [c for c in clusters if c not in train]
        validation = [c for c in rest if eligible(c, "validation")][: (len(rest) + 1) // 2]
        for cluster in clusters:
            pool = (
                "train" if cluster in train else "validation" if cluster in validation else "test"
            )
            assert eligible(cluster, pool), f"cluster {cluster} does not cover {pool}"
            pool_of[cluster] = pool

    return {etf["ticker"]: pool_of[etf["cluster"]] for etf in etfs}


def main(name: str = "etfs_eur") -> None:
    """Recompute and store the pools of a universe, and print their sizes per group."""
    etfs = load_universe(name)["etfs"]
    pools = assign_pools(etfs, pd.read_parquet(store_path(name), columns=["date", "ticker"]))
    write_etf_field(name, "pool", pools, after="cluster")
    table = pd.DataFrame(etfs).assign(pool=lambda df: df["ticker"].map(pools))
    print(pd.crosstab(table["group"], table["pool"], margins=True))
    print("Clusters per pool:", table.groupby("pool")["cluster"].nunique().to_dict())


if __name__ == "__main__":
    main()
