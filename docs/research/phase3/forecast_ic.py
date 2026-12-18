"""Go/no-go for #71: out-of-sample rank IC on the validation split of ridge forecasts.

A ridge (as in the feature screen) is fitted on the train pool over the train split and
predicts the validation pool over the validation split, for two feature sets and three
targets: the 5- and 21-day forward volatility-scaled excess return, and the 21-day
forward realised volatility. Usage: uv run python docs/research/phase3/forecast_ic.py
"""
import numpy as np
import pandas as pd

from config.data import DataLoaderConfigSchema
from config.run import SPLITS
from data.features import FeatureGenerator
from data.loader import load_data
from data.universe import universe_pool
from evaluation.feature_screen import (
    REGISTRY_FEATURES, RIDGE, SEGMENTS, UNIVERSE, candidate_features, design_matrix,
    forward_excess_return, rank_ic,
)


def panel(pool: str, last: str) -> pd.DataFrame:
    """Prices and registry features of a pool up to ``last``, (column, ticker) columns."""
    config = DataLoaderConfigSchema(universe=UNIVERSE, tickers=universe_pool(UNIVERSE, pool))
    frames = [df[df["date"] <= last].copy() for df in load_data(config)]
    generator = FeatureGenerator(FeatureGenerator.equal_weight_returns(frames))
    frames = [generator.generate_features(df, REGISTRY_FEATURES) for df in frames]
    return pd.concat(frames).set_index(["date", "ticker"]).unstack("ticker")


def targets(p: pd.DataFrame) -> dict[str, pd.DataFrame]:
    log_price = np.log(p["adj_close"])
    sigma = log_price.diff().ewm(span=60, min_periods=60).std()  # as in scaled_return
    return {
        "ret_5": forward_excess_return(log_price, 5) / (sigma * np.sqrt(5)),
        "ret_21": forward_excess_return(log_price, 21) / (sigma * np.sqrt(21)),
        "vol_21": log_price.diff().rolling(21).std().shift(-21),
    }


def split_rows(p: pd.DataFrame, split: str, h: int) -> np.ndarray:
    """Dates inside the split whose h-day target ends inside it too."""
    first, last = SPLITS[split]
    dates = p.index
    inside = (dates >= first) & (dates <= last)
    return inside & (np.arange(len(dates)) + h < np.flatnonzero(inside).max() + 1)


def main() -> None:
    train, val = panel("train", SPLITS["train"][1]), panel("validation", SPLITS["validation"][1])
    base = [f"log_return_{k}" for k in range(1, 10)] + [
        f"scaled_return_{a}_{b}" for a, b in SEGMENTS[3:]
    ]
    rows = []
    for name, features in {"RL base features": base, "all screen candidates": None}.items():
        data = {}
        for split, p in (("train", train), ("validation", val)):
            candidates = candidate_features(p)
            chosen = {k: candidates[k] for k in (features or candidates)}
            x, valid = design_matrix(chosen, p["stale"])
            data[split] = (p, x, valid)
        for target in ("ret_5", "ret_21", "vol_21"):
            h = int(target.split("_")[1])
            p, x, valid = data["train"]
            y = targets(p)[target].to_numpy()
            rows_ok = valid & split_rows(p, "train", h)[:, None] & np.isfinite(y)
            xs, ys = x[rows_ok], y[rows_ok]
            ys = ys - ys.mean()
            w = np.linalg.solve(xs.T @ xs + RIDGE * len(ys) * np.eye(xs.shape[1]), xs.T @ ys)
            p, x, valid = data["validation"]
            y = targets(p)[target]
            keep = split_rows(p, "validation", h)
            prediction = pd.DataFrame(np.where(valid, x @ w, np.nan), index=p.index).iloc[keep]
            ic = rank_ic(prediction, pd.DataFrame(y.to_numpy(), index=p.index).iloc[keep])
            spaced = ic.iloc[::h]  # non-overlapping targets for the t-stat
            t = spaced.mean() / spaced.std() * np.sqrt(len(spaced))
            rows.append({"features": name, "target": target, "IC": ic.mean(), "t": t, "dates": len(ic)})
    print(pd.DataFrame(rows).round(4).to_markdown(index=False))


if __name__ == "__main__":
    main()
