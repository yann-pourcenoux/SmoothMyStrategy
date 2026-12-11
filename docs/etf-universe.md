# EUR ETF universe

The project trades a fixed universe of 100 ETFs, listed with their name, ISIN and group in `src/data/universes/etfs_eur.yaml`.

## Correlation clusters

Each ETF also has a `cluster` id: ETFs whose daily log returns correlate above 0.95 share a cluster (single linkage, so a cluster can chain). Training configs may not put a cluster on both the training and the evaluation side. The correlation uses the training period 2010-01-01 to 2018-06-30; pairs with less than a year of common returns there use their full history up to 2021-12-31. Recompute with `uv run python -m data.clusters` after changing the universe or the price store.

## Pools

Each ETF has a `pool`: `train`, `validation` or `test`, the time split whose ETFs it is (splits: README, *Data splits*). Whole clusters go to one pool, and a cluster is only eligible for a pool when all its ETFs cover that split. Training episodes are 504-day windows of the train split (`episode_length`), so an ETF covers train with 252 + 504 + 1 days of prices inside it; an ETF covers validation or test with prices over the whole split plus 252 trading days before it, since evaluation episodes span the whole split. 252 days is the lookback of the baselines' 12-month return and of the planned 12-month features. Per group (the group of the cluster's first ETF), shuffled with a fixed seed, train takes up to 60% of the clusters among the eligible ones, validation half of the rest, test the remainder: 60/20/20 when every cluster is eligible. Only ETFs listed before mid-2015 can train, so no world sector ETF does. Recompute with `uv run python -m data.pools` after recomputing the clusters.

| Group | train | validation | test |
|-------|------:|-----------:|-----:|
| Americas | 2 | 1 | 2 |
| Asia-Pacific | 7 | 2 | 2 |
| Bonds | 8 | 3 | 3 |
| Broad equity | 1 | 1 | 4 |
| Commodities | 1 | 1 | 0 |
| Europe | 9 | 3 | 3 |
| Europe sectors | 6 | 2 | 2 |
| Factors | 2 | 1 | 5 |
| Middle East, Africa, frontier | 2 | 1 | 1 |
| Themes | 6 | 1 | 4 |
| US sectors | 1 | 0 | 3 |
| World sectors | 0 | 6 | 4 |
| **ETFs** | **45** | **22** | **33** |
| **Clusters** | **43** | **21** | **24** |

## Selection rules

- Buyable on Avanza and traded in EUR. All 100 trade on Xetra, so the yfinance ticker is the Xetra symbol plus `.DE`.
- Long-only, unleveraged.
- Spread across regions, single countries, sectors, themes, factors, bonds and commodities, rather than ranked by popularity alone.
- Overlap kept low: when several ETFs track the same index, only the one with the most Avanza owners and longest history is kept. Broad funds (All-World, MSCI World, S&P 500) still overlap with the regional and sector picks.
- Price history on Yahoo Finance from 2019 or earlier, except `VVSM.DE` (semiconductors, Dec 2020).
- Not covered: defence and uranium ETFs (all listed in 2022 or later), physical gold and silver (sold as ETCs, not ETFs), Singapore (`XBAS.DE` has Yahoo data only from 2025).

Source: Avanza's ETF filter (`currencyCodes: eur`, `directions: long`), checked on 2026-12-01. Every ticker's latest Yahoo close matched Avanza's EUR price within 3%.
