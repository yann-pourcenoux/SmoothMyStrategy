"""Study C: supervised predictability of features (rank IC and time-series correlation).

Run from worktree root: uv run python predictability.py
Feature at close t uses prices <= t; forward return h = log P_{t+h} - log P_t.
Filled (forward-filled, no quote) rows are set to NaN before anything is computed.
"""

import numpy as np
import pandas as pd

raw = pd.read_parquet("data/etfs_eur.parquet")
import os, yaml  # noqa: E401,E402
if os.environ.get("EQUITY_ONLY"):  # drop Bonds and Commodities groups
    _u = yaml.safe_load(open("src/data/universes/etfs_eur.yaml"))["etfs"]
    raw = raw[raw.ticker.isin([e["ticker"] for e in _u if e["group"] not in ("Bonds", "Commodities")])]
OUT = "predictability_eq.csv" if os.environ.get("EQUITY_ONLY") else "predictability.csv"
raw.loc[raw.filled, ["adj_close", "high", "low", "volume"]] = np.nan
P = raw.pivot(index="date", columns="ticker", values="adj_close")
H = raw.pivot(index="date", columns="ticker", values="high")
L = raw.pivot(index="date", columns="ticker", values="low")
V = raw.pivot(index="date", columns="ticker", values="volume")
lp = np.log(P)
r1 = lp.diff()


def lag(k):
    return lp.shift(k)


F = {f"log_return_{k}": lp - lag(k) for k in range(1, 10)}
F.update({
    "r(1)": lp - lag(1),
    "r(2..5)": lag(1) - lag(5),
    "r(6..21)": lag(5) - lag(21),
    "r(22..63)": lag(21) - lag(63),
    "r(64..252)": lag(63) - lag(252),
    "mom_12_1": lag(21) - lag(252),
    "rvol_21": r1.rolling(21, min_periods=17).std(),
    "rvol_63": r1.rolling(63, min_periods=50).std(),
    # high/low are unadjusted but ln(H/L) is scale free; zero-range days count as 0
    "parkinson_21": np.sqrt((np.log(H / L) ** 2).rolling(21, min_periods=17).mean() / (4 * np.log(2))),
    "volscaled_ret_63": (lp - lag(63)) / r1.rolling(63, min_periods=50).std(),
    "dist_ma200": P / P.rolling(200, min_periods=160).mean() - 1,
    # zero volume (common pre-2016) treated as missing
    "volume_z_63": (lambda lv: (lv - lv.rolling(63, min_periods=30).mean()) / lv.rolling(63, min_periods=30).std())(
        np.log(V.where(V > 0))
    ),
    "drawdown_252": P / P.rolling(252, min_periods=200).max() - 1,
    "reversal_5": -(lp - lag(5)),
})
FWD = {h: lp.shift(-h) - lp for h in (1, 5, 21)}
PERIODS = {"train 2010-2019": ("2010-01-01", "2020-01-01"), "test 2020-2024": ("2020-01-01", "2025-01-01")}
MIN_XS = 10


def rank_ic(f, y):
    m = f.notna() & y.notna()
    f, y = f.where(m), y.where(m)
    fr, yr = f.rank(axis=1), y.rank(axis=1)
    fr = fr.sub(fr.mean(axis=1), axis=0)
    yr = yr.sub(yr.mean(axis=1), axis=0)
    ic = (fr * yr).sum(axis=1) / np.sqrt((fr**2).sum(axis=1) * (yr**2).sum(axis=1))
    return ic[m.sum(axis=1) >= MIN_XS]


def ts_stats(f, y):
    m = f.notna() & y.notna()
    f, y = f.where(m), y.where(m)
    per_etf = f.corrwith(y)
    per_etf = per_etf[m.sum() >= 250]
    fz = (f - f.mean()) / f.std()  # per-ETF standardised (in-period stats)
    d = pd.DataFrame({"f": fz.stack(), "y": y.stack()}).replace([np.inf, -np.inf], np.nan).dropna()
    slope = (d.f * (d.y - d.y.mean())).sum() / (d.f**2).sum()
    return per_etf.mean(), (per_etf > 0).mean(), d.f.corr(d.y), slope * 1e4


rows = []
for pname, (a, b) in PERIODS.items():
    sl = lambda x: x[(x.index >= a) & (x.index < b)]  # noqa: E731
    for fname, f in F.items():
        for h, y in FWD.items():
            ic = rank_ic(sl(f), sl(y)).dropna()
            nonov = ic.iloc[::h]
            ts_mean, ts_pos, pooled, slope = ts_stats(sl(f), sl(y))
            rows.append({
                "period": pname, "feature": fname, "h": h,
                "IC_mean": ic.mean(), "IC_std": ic.std(),
                "ICIR_ann": ic.mean() / ic.std() * np.sqrt(252),
                "t_naive": ic.mean() / ic.std() * np.sqrt(len(ic)),
                "t_nonoverlap": nonov.mean() / nonov.std() * np.sqrt(len(nonov)),
                "n_dates": len(ic),
                "TS_corr_meanETF": ts_mean, "TS_frac_pos": ts_pos,
                "TS_pooled_corr": pooled, "TS_slope_bp_per_sd": slope,
            })
res = pd.DataFrame(rows)
res.to_csv("docs/research/empirical/" + OUT, index=False)

pd.set_option("display.width", 250)
for h in (1, 5, 21):
    for kind, cols in [("cross-sectional rank IC", ["IC_mean", "IC_std", "ICIR_ann", "t_naive", "t_nonoverlap"]),
                       ("time-series", ["TS_corr_meanETF", "TS_frac_pos", "TS_pooled_corr", "TS_slope_bp_per_sd"])]:
        t = res[res.h == h].pivot(index="feature", columns="period", values=cols)
        t = t.reindex(list(F)).swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)
        t.columns = [f"{p[:5]} {c}" for p, c in t.columns]
        print(f"\n### h={h}d forward log return - {kind}\n")
        print(t.to_markdown(floatfmt=".3f"))

# collinearity of the current features
a, b = PERIODS["train 2010-2019"]
st = pd.DataFrame({k: F[f"log_return_{k}"][(lp.index >= a) & (lp.index < b)].stack() for k in range(1, 10)}).dropna()
print("\n### Pooled Pearson correlation of log_return_1..9 (train 2010-2019, all ETF-days)\n")
print(st.corr().to_markdown(floatfmt=".2f"))
ev = np.linalg.eigvalsh(st.corr().values)[::-1]
print("\nEigenvalues:", np.round(ev, 3), " condition number:", round(ev[0] / ev[-1], 1))

# self-check: rank_ic on perfectly ranked data is 1
_x = pd.DataFrame(np.arange(40.0).reshape(2, 20))
assert np.allclose(rank_ic(_x, _x * 2), 1)
