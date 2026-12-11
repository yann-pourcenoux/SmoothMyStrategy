"""Correlation clusters: ETFs whose daily returns move almost identically.

Run `uv run python -m data.clusters` to recompute the `cluster` field of every ETF in
`src/data/universes/etfs_eur.yaml` from the price store. The config validator rejects a
cluster that appears on both the training and the evaluation side, so near-duplicate
ETFs (e.g. two MSCI World trackers) cannot leak exposure across the split.
"""

import os

import numpy as np
import pandas as pd
import yaml

from data.constants import UNIVERSES_PATH
from data.download import store_path
from data.universe import load_universe, universe_tickers

THRESHOLD = 0.95
TRAIN_START = "2010-01-01"
TRAIN_END = "2018-06-30"
VALIDATION_END = "2021-12-31"
MIN_OVERLAP_DAYS = 252


def correlation_clusters(prices: pd.DataFrame, tickers: list[str]) -> dict[str, int]:
    """Group tickers whose daily log returns correlate above THRESHOLD.

    Single linkage: clusters are the connected components of the graph with an edge
    between two tickers when their correlation is above THRESHOLD, so a cluster can chain
    through intermediate tickers.

    Args:
        prices (pd.DataFrame): Long format with columns `date`, `ticker`, `adj_close`
            and `filled`. Filled (no-quote) rows are ignored.
        tickers (list[str]): Tickers to cluster. Cluster ids are numbered from 0 in
            the order of first appearance in this list.

    Returns:
        dict[str, int]: Cluster id of each ticker.
    """
    quoted = prices[~prices["filled"]]
    returns = np.log(quoted.pivot(index="date", columns="ticker", values="adj_close")).diff()
    corr = returns.loc[TRAIN_START:TRAIN_END].corr(min_periods=MIN_OVERLAP_DAYS)
    # Pairs with less than a year of common returns in the training period (ETFs listed
    # from 2018 on) fall back to their full history up to the end of validation.
    corr = corr.fillna(returns.loc[:VALIDATION_END].corr(min_periods=MIN_OVERLAP_DAYS))
    linked = corr.reindex(index=tickers, columns=tickers).to_numpy() > THRESHOLD

    labels = [-1] * len(tickers)
    next_label = 0
    for start in range(len(tickers)):
        if labels[start] >= 0:
            continue
        labels[start] = next_label
        stack = [start]
        while stack:
            for neighbour in np.flatnonzero(linked[stack.pop()]):
                if labels[neighbour] < 0:
                    labels[neighbour] = next_label
                    stack.append(int(neighbour))
        next_label += 1
    return dict(zip(tickers, labels))


def write_etf_field(name: str, key: str, values: dict, after: str) -> None:
    """Set the `key` field of each ETF in a universe file, keeping its comments.

    The line goes right after the ETF's `after` field line; any previous `key` line is
    replaced.
    """
    path = os.path.join(UNIVERSES_PATH, f"{name}.yaml")
    with open(path, encoding="utf-8") as file:
        lines = [line for line in file if not line.startswith(f"    {key}:")]
    out = []
    for line in lines:
        out.append(line)
        if line.startswith("  - ticker:"):
            ticker = line.split(":", 1)[1].strip()
        elif line.startswith(f"    {after}:"):
            out.append(f"    {key}: {values[ticker]}\n")
    with open(path, "w", encoding="utf-8") as file:
        file.writelines(out)
    load_universe.cache_clear()
    written = {etf["ticker"]: etf[key] for etf in yaml.safe_load("".join(out))["etfs"]}
    assert written == values, f"{path} was not rewritten as expected"


def main(name: str = "etfs_eur") -> None:
    """Recompute and store the clusters of a universe, and print the shared ones."""
    tickers = universe_tickers(name)
    clusters = correlation_clusters(pd.read_parquet(store_path(name)), tickers)
    write_etf_field(name, "cluster", clusters, after="group")
    members = pd.Series(clusters).groupby(lambda ticker: clusters[ticker])
    print(f"{len(members)} clusters for {len(tickers)} ETFs")
    for label, group in members:
        if len(group) > 1:
            print(f"cluster {label}: {list(group.index)}")


if __name__ == "__main__":
    main()
