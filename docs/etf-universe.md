# EUR ETF universe

The project trades a fixed universe of 100 ETFs, listed with their name, ISIN and group in `src/data/universes/etfs_eur.yaml`.

## Correlation clusters

Each ETF also has a `cluster` id: ETFs whose daily log returns correlate above 0.95 share a cluster (single linkage, so a cluster can chain). Training configs may not put a cluster on both the training and the evaluation side. The correlation uses the training period 2010-01-01 to 2018-06-30; pairs with less than a year of common returns there use their full history up to 2021-12-31. Recompute with `uv run python -m data.clusters` after changing the universe or the price store.

## Selection rules

- Buyable on Avanza and traded in EUR. All 100 trade on Xetra, so the yfinance ticker is the Xetra symbol plus `.DE`.
- Long-only, unleveraged.
- Spread across regions, single countries, sectors, themes, factors, bonds and commodities, rather than ranked by popularity alone.
- Overlap kept low: when several ETFs track the same index, only the one with the most Avanza owners and longest history is kept. Broad funds (All-World, MSCI World, S&P 500) still overlap with the regional and sector picks.
- Price history on Yahoo Finance from 2019 or earlier, except `VVSM.DE` (semiconductors, Dec 2020).
- Not covered: defence and uranium ETFs (all listed in 2022 or later), physical gold and silver (sold as ETCs, not ETFs), Singapore (`XBAS.DE` has Yahoo data only from 2025).

Source: Avanza's ETF filter (`currencyCodes: eur`, `directions: long`), checked on 2026-12-01. Every ticker's latest Yahoo close matched Avanza's EUR price within 3%.
