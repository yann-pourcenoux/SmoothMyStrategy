"""Universes: the fixed lists of instruments the project trades, with their metadata."""

import functools
import os

import yaml

from data.constants import UNIVERSES_PATH


@functools.cache
def load_universe(name: str) -> dict:
    """Load a universe file from src/data/universes/<name>.yaml.

    Args:
        name (str): Universe name, e.g. "etfs_eur".

    Raises:
        FileNotFoundError: If the universe file does not exist.

    Returns:
        dict: The universe, with its `currency` and the list of `etfs`.
    """
    path = os.path.join(UNIVERSES_PATH, f"{name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Unknown universe {name!r}: {path} does not exist.")
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)


def universe_tickers(name: str) -> list[str]:
    """Return the tickers of a universe, in file order."""
    return [etf["ticker"] for etf in load_universe(name)["etfs"]]


def universe_clusters(name: str) -> dict[str, int]:
    """Return the correlation cluster of each ticker of a universe."""
    return {etf["ticker"]: etf["cluster"] for etf in load_universe(name)["etfs"]}


def universe_pool(name: str, pool: str) -> list[str]:
    """Return the tickers of a universe in a pool (train, validation or test)."""
    return [etf["ticker"] for etf in load_universe(name)["etfs"] if etf["pool"] == pool]
