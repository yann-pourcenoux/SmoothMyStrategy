"""Download daily prices from Yahoo Finance into one Parquet file per universe.

The store `data/<universe>.parquet` holds one row per (date, ticker) with the raw
prices, plus rows marked `filled` for days where a ticker had no quote but others in the
store did. `data/<universe>.manifest.json` records when the store was updated and each
ticker's range.
"""

import argparse
import datetime
import json
import os

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

from data.constants import DATASET_PATH
from data.universe import load_universe, universe_tickers

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume"]
_YF_COLUMNS = {
    "Date": "date",
    "Ticker": "ticker",
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
MAX_ATTEMPTS = 3
# Days re-fetched on each update, to catch revised adjusted prices and late quotes.
OVERLAP_DAYS = 7
STALE_AFTER_DAYS = 7


def store_path(universe: str, data_path: str = DATASET_PATH) -> str:
    """Path of the Parquet price store of a universe."""
    return os.path.join(data_path, f"{universe}.parquet")


def manifest_path(universe: str, data_path: str = DATASET_PATH) -> str:
    """Path of the JSON manifest of a universe's price store."""
    return os.path.join(data_path, f"{universe}.manifest.json")


def fetch_prices(
    tickers: list[str], start: pd.Timestamp | None = None, require_all: bool = True
) -> pd.DataFrame:
    """Download daily prices, retrying tickers Yahoo returns nothing for.

    Args:
        tickers (list[str]): Tickers to download.
        start (pd.Timestamp | None): First date to fetch. None fetches the full history.
        require_all (bool): Raise if a ticker still has no data after all attempts. Use
            False for incremental updates, where no new day is a normal outcome.

    Returns:
        pd.DataFrame: Long format, columns `date`, `ticker` and PRICE_COLUMNS.
    """
    window = {"start": start.date().isoformat()} if start is not None else {"period": "max"}
    frames = [pd.DataFrame(columns=["date", "ticker", *PRICE_COLUMNS])]
    pending = sorted(tickers)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = yf.download(pending, auto_adjust=False, progress=False, **window)
        if raw is not None and not raw.empty:
            got = (
                raw.stack(level="Ticker", future_stack=True)
                .reset_index()
                .rename(columns=_YF_COLUMNS)
            )
            got = got.dropna(subset=["close"])[["date", "ticker", *PRICE_COLUMNS]]
            frames.append(got)
            pending = sorted(set(pending) - set(got["ticker"]))
        if not pending:
            break
        logger.warning(f"Attempt {attempt}/{MAX_ATTEMPTS}: no data for {pending}")

    if pending and require_all:
        raise RuntimeError(f"No data for {pending} after {MAX_ATTEMPTS} attempts.")
    prices = pd.concat(frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"]).dt.tz_localize(None)
    prices[PRICE_COLUMNS] = prices[PRICE_COLUMNS].astype(float)
    return prices


def check_currency(tickers: list[str], currency: str) -> None:
    """Raise if Yahoo quotes any of the tickers in another currency than the
    universe."""
    wrong = {}
    for ticker in tickers:
        quoted = yf.Ticker(ticker).fast_info.currency
        if quoted != currency:
            wrong[ticker] = quoted
    if wrong:
        raise ValueError(f"Expected prices in {currency}, Yahoo quotes: {wrong}")


def revised_tickers(stored: pd.DataFrame, fresh: pd.DataFrame, rtol: float = 1e-6) -> list[str]:
    """Tickers whose adjusted close changed on days present in both frames.

    Yahoo rescales the whole adjusted history after a dividend or split, so such tickers
    need a full re-download to keep a consistent series.
    """
    both = stored.merge(fresh, on=["date", "ticker"], suffixes=("_stored", "_fresh"))
    same = np.isclose(both["adj_close_stored"], both["adj_close_fresh"], rtol=rtol, atol=0)
    return sorted(both.loc[~same, "ticker"].unique())


def fill_missing_days(prices: pd.DataFrame) -> pd.DataFrame:
    """Give every ticker a row for each trading day of the other tickers.

    Exchange-listed ETFs sometimes have no quote on a day the others trade. Such a day is
    treated as "no trade": prices carry over from the previous day, volume is 0 and the
    row is marked `filled`. Days before a ticker's first or after its last quote are not
    added.

    Args:
        prices (pd.DataFrame): Raw prices, long format.

    Returns:
        pd.DataFrame: Prices on the union of trading days, sorted by date and ticker.
    """
    all_dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    parts = []
    for _, df in prices.groupby("ticker"):
        dates = all_dates[(all_dates >= df["date"].min()) & (all_dates <= df["date"].max())]
        filled = df.set_index("date").reindex(dates)
        filled["filled"] = filled["close"].isna()
        filled = filled.ffill()
        filled.loc[filled["filled"], "volume"] = 0
        parts.append(filled.rename_axis("date").reset_index())
    columns = ["date", "ticker", *PRICE_COLUMNS, "filled"]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts)[columns].sort_values(["date", "ticker"], ignore_index=True)


def update_store(
    universe: str,
    tickers: list[str] | None = None,
    full: bool = False,
    data_path: str = DATASET_PATH,
) -> pd.DataFrame:
    """Download new prices for a universe and write its store and manifest.

    Tickers not yet in the store get their full history; the others are updated from
    OVERLAP_DAYS before their last stored day. Tickers already stored but not requested
    are kept as they are.

    Args:
        universe (str): Universe name.
        tickers (list[str] | None): Subset of the universe to update. None updates all.
        full (bool): Re-download the full history of every requested ticker.
        data_path (str): Directory of the store.

    Returns:
        pd.DataFrame: The new content of the store.
    """
    known = universe_tickers(universe)
    tickers = known if tickers is None else tickers
    unknown = sorted(set(tickers) - set(known))
    if unknown:
        raise ValueError(f"Tickers not in universe {universe!r}: {unknown}")

    path = store_path(universe, data_path)
    stored = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    stored = stored[~stored["filled"]].drop(columns="filled") if len(stored) else stored
    if full and len(stored):
        stored = stored[~stored["ticker"].isin(tickers)]

    stored_tickers = set(stored["ticker"]) if len(stored) else set()
    new = sorted(set(tickers) - stored_tickers)
    existing = sorted(set(tickers) & stored_tickers)

    if existing:
        last = stored[stored["ticker"].isin(existing)].groupby("ticker")["date"].max()
        start = last.min() - pd.Timedelta(days=OVERLAP_DAYS)
        fresh = fetch_prices(existing, start=start, require_all=False)
        revised = revised_tickers(stored, fresh)
        if revised:
            logger.info(f"Adjusted prices revised, re-downloading full history: {revised}")
            stored = stored[~stored["ticker"].isin(revised)]
            fresh = fresh[~fresh["ticker"].isin(revised)]
            new = sorted(set(new) | set(revised))
        stored = pd.concat([stored, fresh]).drop_duplicates(["date", "ticker"], keep="last")

    if new:
        logger.info(f"Downloading full history for {len(new)} tickers")
        check_currency(new, load_universe(universe)["currency"])
        stored = pd.concat([stored, fetch_prices(new)], ignore_index=True)

    prices = fill_missing_days(stored)
    os.makedirs(data_path, exist_ok=True)
    prices.to_parquet(path, index=False)
    _write_manifest(universe, prices, data_path)
    return prices


def _write_manifest(universe: str, prices: pd.DataFrame, data_path: str) -> None:
    """Write the manifest and warn about tickers whose quotes stopped."""
    latest = prices["date"].max()
    per_ticker = {}
    for ticker, df in prices.groupby("ticker"):
        quoted = df[~df["filled"]]
        last = quoted["date"].max()
        if (latest - last).days > STALE_AFTER_DAYS:
            logger.warning(f"{ticker}: last quote {last.date()}, store goes to {latest.date()}")
        per_ticker[ticker] = {
            "first": str(df["date"].min().date()),
            "last": str(last.date()),
            "rows": len(df),
            "filled_days": int(df["filled"].sum()),
        }
    manifest = {
        "universe": universe,
        "updated_at": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "tickers": per_ticker,
    }
    with open(manifest_path(universe, data_path), "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download prices from Yahoo Finance.")
    parser.add_argument("--universe", default="etfs_eur", help="Universe to download.")
    parser.add_argument(
        "--tickers", nargs="+", default=None, help="Subset of the universe to update."
    )
    parser.add_argument(
        "--full", action="store_true", help="Re-download the full history of the tickers."
    )
    parser.add_argument("--output_path", default=DATASET_PATH, help="Directory of the store.")
    return parser.parse_args()


def main():
    """Main function."""
    args = _parse_args()
    logger.info(f"Updating {store_path(args.universe, args.output_path)} ...")
    prices = update_store(args.universe, args.tickers, args.full, args.output_path)
    logger.info(f"Done: {prices['ticker'].nunique()} tickers, up to {prices['date'].max().date()}.")


if __name__ == "__main__":
    main()
