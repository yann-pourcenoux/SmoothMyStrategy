"""Study A: classic baselines on fixed eval splits.

Run: uv run python baselines.py  (from the worktree root, data/ symlinked)
Signals use info up to close t; weights set at close t earn return t->t+1 (no look-ahead).
Reward = sum_t [log(V_{t+1}/V_t) - log(mean_i P_{i,t+1}/P_{i,t})], the env's definition.
"""

import numpy as np
import pandas as pd

COST = 0.001  # 10 bps per side
ETFS10 = [
    "EUNL.DE", "EXS1.DE", "SXR2.DE", "IQQJ.DE", "IQQ5.DE",
    "XDWT.DE", "EXV1.DE", "IS3Q.DE", "IUSM.DE", "EXXY.DE",
]

raw = pd.read_parquet("data/etfs_eur.parquet")
PX = raw.pivot(index="date", columns="ticker", values="adj_close")


def run(px, start, end, weight_fn, rebal, cost):
    """Simulate. weight_fn(t_idx, hist_px) -> target weights (Series, sum<=1, rest cash).

    rebal: 'daily', 'monthly', 'never'. Initial buy happens at close of first day.
    Returns (daily simple portfolio returns from day0->day1 onward, total turnover).
    """
    full = px[px.index < end]
    idx = full.index.get_indexer(full.index[full.index >= start])
    rets = full.pct_change().fillna(0.0).values
    month = full.index.month
    w = np.zeros(full.shape[1])  # current (drifted) weights
    out, turnover = [], 0.0
    for k, t in enumerate(idx):
        is_rebal = (
            k == 0
            or rebal == "daily"
            or (rebal == "monthly" and month[t] != month[idx[k - 1]])
        )
        cost_t = 0.0
        if is_rebal:
            tgt = np.nan_to_num(np.asarray(weight_fn(t, full.iloc[: t + 1]), dtype=float))
            to = np.abs(tgt - w).sum()
            turnover += to
            cost_t = to * cost
            w = tgt
        if k == len(idx) - 1:
            break
        r = rets[t + 1]
        gross = 1 + (w * r).sum()
        out.append((1 - cost_t) * gross - 1)
        w = w * (1 + r) / gross
    return pd.Series(out, index=full.index[idx[1:]]), turnover


def stats(r, px, start, end):
    sub = px[(px.index >= start) & (px.index < end)]
    ew_log = np.log(sub.pct_change().dropna().add(1).mean(axis=1))
    v = (1 + r).cumprod()
    dd = (v / v.cummax() - 1).min()
    ann = v.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
    reward = (np.log1p(r).values - ew_log.values).sum()
    return dict(ann_ret=ann, vol=vol, sharpe=sharpe, max_dd=dd, reward=reward)


def strategies(n):
    eq = lambda t, h: np.ones(n) / n  # noqa: E731

    def invvol(t, h):
        v = np.log(h).diff().iloc[-63:].std().values
        w = 1 / v
        return w / np.nansum(w)

    def mom121(h):
        if len(h) < 253:
            return np.full(h.shape[1], np.nan)
        return (h.iloc[-22] / h.iloc[-253] - 1).values

    def tsmom(t, h):
        return (mom121(h) > 0) / n

    def xsmom(t, h):
        m = mom121(h)
        top = np.argsort(-np.nan_to_num(m, nan=-np.inf))[:3]
        w = np.zeros(n)
        w[top] = 1 / 3
        return w

    def half(t, h):  # env initial state: 1/(n+1) each, rest cash, never touched
        return np.ones(n) / (n + 1)

    return [
        ("cash", lambda t, h: np.zeros(n), "never"),
        ("env no-op (1/(n+1) split, drift)", half, "never"),
        ("buy&hold EW (no rebal)", eq, "never"),
        ("EW daily rebal", eq, "daily"),
        ("EW monthly rebal", eq, "monthly"),
        ("inverse-vol 63d monthly", invvol, "monthly"),
        ("TS-mom 12-1 monthly", tsmom, "monthly"),
        ("XS-mom 12-1 top-3 monthly", xsmom, "monthly"),
    ]


def table(tickers, start, end, title):
    px = PX[tickers].loc[:end]
    assert px.loc[start:].notna().all().all(), "missing prices in eval window"
    rows = []
    n = len(tickers)
    for name, fn, rebal in strategies(n):
        if n == 1 and name.startswith("XS-mom"):
            continue
        for c in (0.0, COST):
            r, to = run(px, start, end, fn, rebal, c)
            s = stats(r, px, start, end)
            if name == "EW daily rebal" and c == 0:
                assert abs(s["reward"]) < 1e-9, s  # self-check: env reward of the benchmark is 0
            rows.append(dict(strategy=name, cost_bps=int(c * 1e4), turnover=to, **s))
    df = pd.DataFrame(rows)
    print(f"\n### {title}  ({start} to {end}, {len(r)} daily returns)\n")
    print(df.to_markdown(index=False, floatfmt=".3f"))


table(["EUNL.DE"], "2023-01-01", "2025-01-01", "(i) single-ticker eval split EUNL.DE")
table(ETFS10, "2022-01-01", "2025-01-01", "(ii) 10-ETF split " + ",".join(ETFS10))
table(["SXR8.DE"], "2021-01-01", "2023-01-01", "(extra) single-ticker TRAIN split SXR8.DE")
