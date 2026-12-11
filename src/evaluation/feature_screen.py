"""Supervised screen of candidate features: daily rank IC and a purged walk-forward
ridge.

Run `uv run python -m evaluation.feature_screen` to rewrite
docs/research/feature_screen.md. Uses the train pool and the train split only, and the
repo's FeatureGenerator, so it scores the values the model would see. Method:
docs/research/features.md, section 3a.
"""

import datetime

import numpy as np
import pandas as pd

from config.data import DataLoaderConfigSchema
from config.run import SPLITS
from data.features import FeatureGenerator
from data.loader import load_data
from data.universe import universe_pool

UNIVERSE = "etfs_eur"
OUTPUT = "docs/research/feature_screen.md"
HORIZONS = (1, 5, 21)
MIN_XS = 10  # fewest ETFs on a date for its rank IC to count
SEGMENTS = [(0, 1), (1, 5), (5, 21), (21, 63), (63, 126), (126, 252)]
SCREENED_REGISTRY_FEATURES = [f"log_return_{k}" for k in range(1, 10)] + [
    f"scaled_return_{a}_{b}" for a, b in SEGMENTS
]
REGISTRY_FEATURES = SCREENED_REGISTRY_FEATURES + [
    "scaled_return_21_252",
    "volatility_21",
    "volatility_63",
    "volatility_252",
    "stale",
]
N_FOLDS = 5
RIDGE = 0.1  # penalty per training row on cross-sectional z-scores; shortcut: not tuned
CLUSTER_RHO = 0.7
N_PERMUTATIONS = 3
PASS_T = 3.0


def load_panel() -> pd.DataFrame:
    """Return prices and registry features of the train pool up to the end of the train
    split, as a frame indexed by date with (column, ticker) columns."""
    last = SPLITS["train"][1]
    config = DataLoaderConfigSchema(universe=UNIVERSE, tickers=universe_pool(UNIVERSE, "train"))
    generator = FeatureGenerator()
    frames = [
        generator.generate_features(df[df["date"] <= last].copy(), REGISTRY_FEATURES)
        for df in load_data(config)
    ]
    return pd.concat(frames).set_index(["date", "ticker"]).unstack("ticker")


def candidate_features(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build the candidates of features.md section 5 that need no new registry code.

    Args:
        panel (pd.DataFrame): Output of load_panel.

    Returns:
        dict[str, pd.DataFrame]: Date x ticker frame of each candidate.
    """
    features = {name: panel[name] for name in SCREENED_REGISTRY_FEATURES}
    features["mom_12_1"] = panel["scaled_return_21_252"]
    # log is monotone: the rank IC of log_volatility_n is that of volatility_n
    features["log_volatility_21"] = np.log(panel["volatility_21"])
    features["log_volatility_63"] = np.log(panel["volatility_63"])
    features["vol_term_21_252"] = np.log(panel["volatility_21"] / panel["volatility_252"])
    log_price = np.log(panel["adj_close"])
    returns = log_price.diff()
    sigma = returns.ewm(span=60, min_periods=60).std()  # as in scaled_return
    features["drawdown_252"] = (log_price - log_price.rolling(252).max()) / (sigma * np.sqrt(252))
    features["stale_share_21"] = panel["stale"].rolling(21).mean()
    garman_klass = 0.5 * np.log(panel["high"] / panel["low"]) ** 2 - (2 * np.log(2) - 1) * (
        np.log(panel["adj_close"] / panel["open"]) ** 2
    )
    features["garman_klass_ratio"] = np.log(np.sqrt(garman_klass.ewm(span=21).mean()) / sigma)
    # Pool-wide equal weight stands in for the episode's equal weight
    equal_weight = returns.mean(axis=1)
    features["beta_ew_63"] = (
        returns.rolling(63).cov(equal_weight).div(equal_weight.rolling(63).var(), axis=0)
    )
    features["corr_ew_63"] = returns.rolling(63).corr(equal_weight)
    # Zero volatility or range (long stale runs) gives log 0: treat as missing
    return {name: f.replace([np.inf, -np.inf], np.nan) for name, f in features.items()}


def forward_excess_return(log_price: pd.DataFrame, h: int) -> pd.DataFrame:
    """Return log P_(t+h) - log P_t minus its cross-sectional mean on date t.

    The target at t uses prices after t only; it is NaN when t+h is past the data.
    """
    forward = log_price.shift(-h) - log_price
    return forward.sub(forward.mean(axis=1), axis=0)


def rank_ic(feature: pd.DataFrame, target: pd.DataFrame) -> pd.Series:
    """Return the daily cross-sectional Spearman correlation of feature and target.

    Dates with fewer than MIN_XS ETFs having both values are dropped.
    """
    both = feature.notna() & target.notna()
    feature_rank = feature.where(both).rank(axis=1)
    target_rank = target.where(both).rank(axis=1)
    feature_rank = feature_rank.sub(feature_rank.mean(axis=1), axis=0)
    target_rank = target_rank.sub(target_rank.mean(axis=1), axis=0)
    ic = (feature_rank * target_rank).sum(axis=1) / np.sqrt(
        (feature_rank**2).sum(axis=1) * (target_rank**2).sum(axis=1)
    )
    return ic[both.sum(axis=1) >= MIN_XS].dropna()


def ic_stats(ic: pd.Series, h: int, middle: pd.Timestamp) -> dict[str, float]:
    """Summarise a daily IC series; the t-stat uses every h-th date so targets do not
    overlap."""
    non_overlapping = ic.iloc[::h]
    return {
        "IC": ic.mean(),
        "IC std": ic.std(),
        "ICIR": ic.mean() / ic.std(),
        "t": non_overlapping.mean() / non_overlapping.std() * np.sqrt(len(non_overlapping)),
        "IC 1st half": ic[ic.index < middle].mean(),
        "IC 2nd half": ic[ic.index >= middle].mean(),
    }


def purged_train_dates(n_dates: int, test_start: int, h: int, embargo: int) -> np.ndarray:
    """Return the mask of dates that can train a walk-forward fold starting at
    test_start.

    Only earlier dates train. Purge: the target of date t spans t+1..t+h, so t is
    dropped when t+h reaches the test fold. Embargo: `embargo` more dates are dropped
    before the fold, against serial correlation the purge does not cover.
    """
    return np.arange(n_dates) + h + embargo < test_start


def cross_sectional_z(feature: pd.DataFrame) -> np.ndarray:
    """Return a feature z-scored across ETFs on each date and clipped to [-5, 5]."""
    z = feature.sub(feature.mean(axis=1), axis=0).div(feature.std(axis=1), axis=0)
    return z.clip(-5, 5).to_numpy()


def cluster_features(corr: pd.DataFrame, threshold: float) -> list[list[str]]:
    """Group features linked by a chain of |correlation| above threshold."""
    clusters: list[list[str]] = []
    for name in corr.columns:
        linked = [c for c in clusters if (corr.loc[name, c].abs() > threshold).any()]
        clusters = [c for c in clusters if c not in linked] + [
            [m for c in linked for m in c] + [name]
        ]
    return clusters


def oos_ic(prediction: np.ndarray, target: np.ndarray, dates: pd.Index) -> pd.Series:
    """Return the daily rank IC of out-of-sample predictions."""
    return rank_ic(pd.DataFrame(prediction, index=dates), pd.DataFrame(target, index=dates))


class WalkForwardRidge:
    """Ridge fitted per walk-forward fold on rows (date, ETF), predicting the target.

    Args:
        x (np.ndarray): Features, shape (dates, ETFs, features), finite on valid rows.
        y (np.ndarray): Target, shape (dates, ETFs).
        valid (np.ndarray): Rows to train and score on, shape (dates, ETFs).
        h (int): Target horizon in days, also the embargo.
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, valid: np.ndarray, h: int):
        self.x, self.y, self.valid = x, y, valid
        bounds = np.linspace(0, len(y), N_FOLDS + 2).astype(int)
        self.folds = list(zip(bounds[1:-1], bounds[2:]))
        self.train = [purged_train_dates(len(y), start, h, embargo=h) for start, _ in self.folds]

    def fit(self, columns: list[int]) -> list[np.ndarray]:
        """Return the ridge weights of each fold, using the given feature columns."""
        weights = []
        for train in self.train:
            rows = self.valid & train[:, None]
            x, y = self.x[rows][:, columns], self.y[rows]
            penalty = RIDGE * len(y) * np.eye(len(columns))
            weights.append(np.linalg.solve(x.T @ x + penalty, x.T @ y))
        return weights

    def predict(self, weights: list[np.ndarray], columns: list[int], x: np.ndarray) -> np.ndarray:
        """Return out-of-sample predictions, NaN outside test folds and valid rows."""
        prediction = np.full(self.y.shape, np.nan)
        for (start, end), w in zip(self.folds, weights):
            prediction[start:end] = x[start:end][:, :, columns] @ w
        return np.where(self.valid, prediction, np.nan)


def permute_within_dates(
    x: np.ndarray, valid: np.ndarray, columns: list[int], rng: np.random.Generator
) -> np.ndarray:
    """Shuffle the given features together across the valid ETFs of each date."""
    permuted = x.copy()
    for date in range(len(x)):
        etfs = np.flatnonzero(valid[date])
        permuted[date, etfs[:, None], columns] = x[date, rng.permutation(etfs)[:, None], columns]
    return permuted


def design_matrix(
    features: dict[str, pd.DataFrame], stale: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Stack the cross-sectional z-scores of the features.

    Returns:
        The features, shape (dates, ETFs, features), 0 on invalid rows, and the valid
        rows: not stale and every feature available.
    """
    x = np.stack([cross_sectional_z(feature) for feature in features.values()], axis=-1)
    valid = (stale.to_numpy() == 0) & np.isfinite(x).all(axis=-1)
    return np.where(valid[..., None], x, 0.0), valid


def ridge_screen(
    x: np.ndarray,
    valid: np.ndarray,
    target: pd.DataFrame,
    names: list[str],
    clusters: list[list[str]],
    h: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Score a walk-forward ridge at horizon h.

    Returns:
        The full model's out-of-sample IC stats (halves of the out-of-sample dates), the
        single-feature out-of-sample IC of each feature, and the IC drop when each
        cluster is permuted.
    """
    y = target.to_numpy()
    valid = valid & np.isfinite(y)
    dates = target.index
    model = WalkForwardRidge(x, y, valid, h)
    full = list(range(len(names)))
    weights = model.fit(full)
    base = oos_ic(model.predict(weights, full, x), y, dates)
    single = {
        name: oos_ic(model.predict(model.fit([j]), [j], x), y, dates).mean()
        for j, name in enumerate(names)
    }
    rng = np.random.default_rng(0)
    drops = {}
    for cluster in clusters:
        columns = [names.index(name) for name in cluster]
        permuted = [
            oos_ic(
                model.predict(weights, full, permute_within_dates(x, valid, columns, rng)), y, dates
            ).mean()
            for _ in range(N_PERMUTATIONS)
        ]
        drops[", ".join(cluster)] = base.mean() - np.mean(permuted)
    return ic_stats(base, h, base.index[len(base) // 2]), single, drops


def passes(stats: pd.DataFrame) -> bool:
    """Pass rule: |t| > 3 at two or more horizons, each with the same sign in both
    halves."""
    same_sign = np.sign(stats["IC 1st half"]) == np.sign(stats["IC 2nd half"])
    return int(((stats["t"].abs() > PASS_T) & same_sign).sum()) >= 2


def main() -> None:
    """Run the screen and write the markdown report."""
    first, last = SPLITS["train"]
    panel = load_panel()
    features = {name: f.loc[first:] for name, f in candidate_features(panel).items()}
    stale = panel["stale"].loc[first:]
    log_price = np.log(panel["adj_close"])
    not_stale = stale == 0
    targets = {h: forward_excess_return(log_price, h).loc[first:] for h in HORIZONS}
    middle = stale.index[len(stale) // 2]

    ic_rows = []
    for name, feature in features.items():
        for h, target in targets.items():
            ic = rank_ic(feature.where(not_stale), target.where(not_stale))
            ic_rows.append({"feature": name, "h": h, **ic_stats(ic, h, middle)})
    ic_table = pd.DataFrame(ic_rows)
    verdict = ic_table.groupby("feature", sort=False).apply(passes)

    lines = [
        "# Supervised feature screen",
        "",
        f"Generated on {datetime.date.today()} by `uv run python -m evaluation.feature_screen`"
        " (`src/evaluation/feature_screen.py`). Do not edit by hand.",
        "",
        f"Train pool of `{UNIVERSE}` ({stale.shape[1]} ETFs), train split {first} to {last},"
        f" {len(stale)} dates. Stale rows (volume 0 or high equal to low) are excluded.",
        "Target: forward log return from close t to close t+h, minus its equal-weight mean"
        " across the pool on date t. Method: [features.md](features.md), section 3a.",
        "",
        "## Verdict",
        "",
        f"Pass rule: |t| > {PASS_T:g} at two or more horizons, each with the same IC sign in"
        " both halves of the train split.",
        "",
    ]
    summary = ic_table.pivot(index="feature", columns="h", values=["IC", "t"]).loc[list(features)]
    summary.columns = [f"{stat} h={h}" for stat, h in summary.columns]
    summary["same sign in halves (h=1/5/21)"] = [
        "/".join(
            "yes" if np.sign(r["IC 1st half"]) == np.sign(r["IC 2nd half"]) else "no"
            for _, r in ic_table[ic_table.feature == name].iterrows()
        )
        for name in summary.index
    ]
    summary["pass"] = verdict.loc[summary.index].map({True: "**pass**", False: "fail"})
    lines += [summary.to_markdown(floatfmt=".3f"), ""]

    for h in HORIZONS:
        table = ic_table[ic_table.h == h].drop(columns="h").set_index("feature")
        lines += [
            f"## Rank IC, h={h}",
            "",
            "Daily cross-sectional Spearman IC. ICIR is per date (not annualised). t uses one"
            f" date in {h}.",
            "",
            table.to_markdown(floatfmt=".4f"),
            "",
        ]

    lines += [
        "## Purged walk-forward ridge",
        "",
        f"Each feature is z-scored across the pool on each date and clipped to ±5. The dates"
        f" are cut into {N_FOLDS + 1} blocks; each of the last {N_FOLDS} is a test fold whose"
        " model trains on all earlier dates, minus a purge of h dates (targets that reach the"
        " fold) and an embargo of h more. Closed-form ridge, penalty"
        f" {RIDGE:g} per training row, no intercept (the target is demeaned per date). Rows"
        " need every feature, so an ETF joins once its 252-day features exist. Scores are the"
        " mean daily rank IC of the out-of-sample predictions.",
        "",
    ]
    names = list(features)
    x, valid = design_matrix(features, stale)
    corr = pd.DataFrame(x[valid], columns=names).corr(method="spearman")
    clusters = cluster_features(corr, CLUSTER_RHO)
    single_rows, drop_lines = {}, []
    for h, target in targets.items():
        stats, single, drops = ridge_screen(x, valid, target, names, clusters, h)
        single_rows[f"SFI IC h={h}"] = single
        lines.append(
            f"- h={h}: all features, out-of-sample IC {stats['IC']:.4f}, t {stats['t']:.2f},"
            f" halves {stats['IC 1st half']:.4f} / {stats['IC 2nd half']:.4f}."
        )
        drop_lines.append(pd.Series(drops, name=f"IC drop h={h}"))
    clusters_table = pd.concat(drop_lines, axis=1)
    clusters_table.index.name = "cluster"
    lines += [
        "",
        "### Single-feature importance",
        "",
        "Out-of-sample IC of a ridge on that feature alone: its rank IC, with the sign learned"
        " on past folds. Immune to substitution between correlated features.",
        "",
        pd.DataFrame(single_rows).to_markdown(floatfmt=".4f"),
        "",
        "### Clustered permutation importance",
        "",
        f"Features linked by a chain of pooled |Spearman| > {CLUSTER_RHO} form a cluster"
        " (single linkage, on the ridge inputs). A cluster's features are shuffled together"
        " across ETFs within each date, on the test folds of the full model; the table shows"
        f" the drop in out-of-sample IC, averaged over {N_PERMUTATIONS} shuffles. Positive"
        " means the model uses the cluster.",
        "",
        clusters_table.to_markdown(floatfmt=".4f"),
        "",
        "## Caveats",
        "",
        f"- Multiple testing: {len(features)} features x {len(HORIZONS)} horizons ="
        f" {len(features) * len(HORIZONS)} tests, so a few |t| near 2 are expected by chance."
        " |t| > 3 and the sign check guard against this, not fully.",
        "- Effective breadth is smaller than the pool: correlated ETFs (same index, same asset"
        " class) move together, so the daily IC rests on fewer independent bets than ETFs and"
        " the t-stats are optimistic.",
        "- For h > 1 the t-stat uses one date in h (about 430 dates at h=5, 100 at h=21), so"
        " its sign can differ from the mean IC over all dates; the t is the noisier number.",
        "- Cross-sectional z-scores (features.md #4) and beta or correlation to the equal"
        " weight (#5, #6) need the episode's ETFs. Here the z-score is taken across the whole"
        " pool (it leaves the rank IC unchanged, so it is the ridge input instead of a row) and"
        " beta_ew_63 and corr_ew_63 use the pool-wide equal weight. Both approximate what an"
        " episode of a few ETFs would give.",
        "- log_volatility_n has the rank IC of volatility_n; only the ridge sees the difference.",
        "- Market-level features (#10 market context, #11 turn-of-month) are the same for every"
        " ETF on a date, so they have no cross-sectional IC and are not screened.",
        "- mom_12_1 is the registry's scaled_return_21_252 (vol-scaled 12-1 momentum).",
        "- The ridge penalty and fold count are fixed, not tuned. The ridge halves are the"
        " halves of its out-of-sample dates, not of the train split.",
        "- The pool grows over the split as ETFs list, so early dates have fewer ETFs (dates"
        f" with fewer than {MIN_XS} are dropped from the IC).",
    ]
    with open(OUTPUT, "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
