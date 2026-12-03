# Empirical study: baselines, RL seed noise, feature predictability

Three studies, plus two extras: a 25-epoch, 5-seed RL run to test the "peaks then declines" pattern, and an equity-only re-run of study C. Run on main at commit `efed512` (December 2026), about 40 minutes of wall clock. The headline is that the RL agent never reliably beats simply holding the ETF, and runs are not reproducible from the seed.

Scripts are in `scripts/`, result tables next to this file. Run scripts from the repo root with `uv run python docs/research/empirical/scripts/<script>`. Throwaway research code: not tested, not linted.

## A) Baselines

**Read this first: an eval episode does not start fully invested.** The env's reset gives each of N ETFs and cash a 1/(N+1) share, so the single-ticker eval starts 50% ETF / 50% cash. A policy that never trades ("env no-op" below) scores -0.178 on EUNL, not 0. Reward 0 means holding the ETF with every euro.

**(i) EUNL.DE, 2023-01-01 to 2025-01-01, 508 daily returns, 0 bps cost**

| strategy | ann. return | vol | Sharpe | max DD | reward |
|---|---|---|---|---|---|
| cash | 0.0% | 0 | n/a | 0 | **-0.394** |
| env no-op (50% cash, never trades) | 11.3% | 6.0% | 1.82 | -4.7% | **-0.178** |
| buy & hold = EW daily = EW monthly = inverse-vol (one ETF, so identical) | 21.6% | 11.0% | 1.83 | -8.1% | 0.000 |
| time-series momentum 12-1, monthly | 17.8% | 9.5% | 1.77 | -8.1% | -0.064 |

- With 10 bps per side, the cost is only the initial buy (about -0.001); TS-momentum drops to -0.067.
- On the train split (SXR8.DE 2021–2022), the same TS-momentum scores **+0.101** and cash -0.197. The same rule wins in train and loses in eval.

**(ii) 10 ETFs, 2022-01-01 to 2025-01-01, 765 returns.** The ETFs are EUNL, EXS1, SXR2, IQQJ, IQQ5, XDWT, EXV1, IS3Q, IUSM and EXXY.

| strategy | turnover | ann. return | Sharpe | max DD | reward, 0 bps | reward, 10 bps |
|---|---|---|---|---|---|---|
| cash | 0 | 0% | n/a | 0 | -0.325 | -0.325 |
| env no-op (1/11 each, never trades) | 0.91 | 9.9% | 0.93 | -9.6% | -0.038 | -0.039 |
| buy & hold EW, no rebalancing | 1.0 | 10.8% | 0.93 | -10.5% | -0.014 | -0.015 |
| EW daily rebalanced | 6.0 | 11.3% | 1.00 | -10.2% | 0.000 | -0.006 |
| EW monthly | 2.1 | 11.2% | 0.99 | -10.3% | -0.004 | -0.006 |
| inverse-vol 63d, monthly | 4.1 | 8.8% | 0.90 | -10.0% | -0.069 | -0.073 |
| TS-momentum 12-1 | 6.5 | 7.2% | 0.82 | -8.5% | -0.115 | -0.121 |
| cross-sectional momentum, top 3 of 10 | 16.0 | 7.6% | 0.53 | -15.3% | -0.103 | -0.119 |

None of the classic tilts beats the daily-rebalanced EW benchmark in 2022–2024. The script asserts that EW daily at 0 bps scores exactly 0.

## B) RL seed noise (train_single_ticker, eval on EUNL)

| setting | final-epoch reward, mean ± std [min, max] | best-epoch reward, mean ± std [min, max] | final Sharpe, mean |
|---|---|---|---|
| default lr 1e-2, 10 epochs, seeds 0–4 | -0.091 ± 0.078 [-0.172, +0.026] | -0.072 ± 0.064 [-0.139, +0.026] | 2.14 |
| default lr 1e-2, 25 epochs, seeds 0–4 | -0.173 ± 0.146 [-0.394, +0.011] | -0.024 ± 0.039 [-0.086, +0.011] (best epochs 5, 12, 18, 23, 24) | 1.98 |
| all three lrs 3e-4, 10 epochs, seeds 0–5 | -0.208 ± 0.113 [-0.334, -0.024] | -0.012 ± 0.008 [-0.023, -0.004] (best epochs 0–3 for 5 of 6) | 1.77 |

- **Against buy & hold (reward 0):** only one seed in each lr 1e-2 batch ends above 0. Across all 175 logged epochs, the share above 0 is 8% (10-epoch runs), 1.6% (25-epoch) and 0% (lr 3e-4). The typical result sits between the no-op (-0.178) and buy & hold.
- **Eval Sharpe is misleading:** it often reaches 2.2–2.7, above buy & hold's 1.83, while the reward is negative. Sharpe does not penalise sitting in cash.
- **Swings between epochs are as large as the differences between seeds:** one seed jumps -0.000 → -0.243 between consecutive epochs.
- **No clean peak-then-decline over 25 epochs.** Mean reward over epochs 0–4 is -0.150, and later 5-epoch blocks range from -0.108 to -0.172. Best epochs fall anywhere from 5 to 24.
- **One full collapse:** the 25-epoch seed 4 goes all cash (reward exactly -0.394, Sharpe NaN) for epochs 16–21 and 24, with alpha down to 1e-34.
- **Alpha, lr 1e-2:** about 1e-3 after epoch 0, then 1e-4 to 1e-5, and below 1e-7 on two of five 25-epoch seeds.
- **Alpha, lr 3e-4:** identical on every seed and falls by exactly ×e^-0.3 per epoch (0.741 → 0.051 by epoch 9). That is 1000 steps × 3e-4: the alpha optimizer takes its maximum step every step, so alpha never settles in 10 epochs.
- **Lower lr does not fix the decline; it moves the best epoch earlier.** The best is at epoch 0–3 (reward close to 0, i.e. near buy & hold), then the final reward falls to -0.21 on average.
- **Runs are not reproducible from the seed:** seed 0 run with 10 and with 25 epochs (same schedule, since T_max does not depend on num_epochs) already differs at epoch 0: -0.298 vs -0.056. Comparing configs on a single seed is therefore unreliable. I did not find the cause.

## C) Predictability, all 100 ETFs

IC is the daily cross-sectional rank correlation between a feature and the forward return. The t-statistic for h>1 uses one date every h days, so overlapping windows do not inflate it. The full tables also include IC std, annualised ICIR, a naive t and time-series statistics.

| feature | IC, h=1d, train / test | t, h=1d, train / test | IC, h=21d, train / test |
|---|---|---|---|
| log_return_1 | -0.007 / -0.015 | -1.3 / -2.0 | -0.008 / +0.004 |
| log_return_5 | -0.019 / -0.005 | -3.3 / -0.6 | -0.018 / +0.008 |
| log_return_9 | -0.012 / -0.001 | -2.1 / -0.2 | -0.018 / +0.011 |
| r(2..5) | -0.017 / -0.003 | -2.9 / -0.4 | -0.013 / +0.008 |
| r(64..252) | +0.012 / **+0.032** | 2.0 / **4.2** | +0.001 / +0.046 |
| momentum 12-1 | +0.016 / **+0.029** | 2.6 / **3.6** | +0.017 / +0.030 |
| realised vol 21d | +0.009 / +0.011 | 1.2 / 1.2 | +0.027 / +0.034 |
| distance from 200d MA | +0.004 / +0.022 | 0.6 / 2.9 | +0.006 / +0.023 |
| volume z-score 63d | +0.002 / +0.013 | 0.7 / 3.8 | +0.005 / +0.006 |
| reversal 5d | +0.019 / +0.005 | 3.3 / 0.6 | +0.018 / -0.008 |

- **The current features are weak, and the effect fades out of sample.** log_return_k shows a short-term reversal in 2010–2019 (IC about -0.01 to -0.02, t up to -3.3) that mostly disappears in 2020–2024. At 21 days their sign flips between periods.
- **Daily IC std is about 0.27–0.29**, so the annualised ICIR stays below about 1.1 for log_return_k (max |ICIR| about 1.3 at 5 days).
- **Long-horizon momentum is the only signal positive in both periods,** and stronger in test (ICIR up to 2.4 at 5d, 2.6 at 21d).
- **The volatility features' positive IC is an asset-class effect.** Excluding Bonds and Commodities, it turns negative or zero (rvol_21 at h=1d: -0.003 / -0.004). Momentum survives within equities (train / test IC +0.014 / +0.023 at h=1d; t 2.6 / 3.1).
- **Time-series view (each ETF against its own history):**
  - Momentum correlates negatively with forward returns: pooled correlation -0.08 at 21d in both periods, negative in 84–89% of ETFs.
  - Volatility correlates positively: +0.08 / +0.14 at 21d, positive in about 87–90% of ETFs.
  - log_return_1 at 1d: -0.039 / -0.023.
- **Collinearity:** adjacent log_return_k are correlated 0.67 to 0.92 (log_return_1 to 2 is 0.67; 8 to 9 is 0.92). The first eigenvalue is 6.3 of 9 and the condition number is 108, so the nine inputs carry roughly two or three independent directions.

## Caveats

- About 70 feature × horizon × period cells were tested, so some |t| around 2 is expected by chance.
- The cross-section changes over time: about 60 ETFs in 2010, about 95 after 2016.
- The time-series statistics standardise each feature with in-period statistics, which mildly biases correlations of overlapping returns negative.
- `filled` rows are forward-filled days with no quote (818 rows). I set them to NaN before computing anything.
- Volume is 0 on 15–22% of rows in 2009–2014 (100% in 2008). I treated zeros as missing, so the volume z-score is unreliable before about 2016.
- In study A, costs are charged on traded weight including the initial buy, and buy & hold is never rebalanced.

## Surprises

- The 50%-cash start of the eval env (-0.178 for doing nothing).
- The seed does not reproduce runs.
- Sharpe and reward disagree.
- The vol-feature IC reverses sign once bonds are removed.
- Lowering the lr moves the best epoch to 0–3 instead of preventing the decline.

## Commands and files

- `baselines.py` → `baselines_out.md` (Study A; the script includes an extra SXR8 train-split table)
- `predictability.py`, then `summarize_c.py [csv]` → `predictability.csv`, `predictability_summary.md`; full outputs incl. correlation matrix in `predictability_out.md`. Set `EQUITY_ONLY=1` for the equity-only run → `predictability_eq.csv` / `predictability_eq_summary.md`.
- `launch_rl.sh TAG SEED [overrides]` (`NUM_EPOCHS` environment variable, default 10) runs `rl_wrapper.py`, with 2 threads per run and 8 runs in parallel. Logs are in `rl/`.
- `read_wandb.py` parses the offline `.wandb` files under the worktree's `outputs/` into `rl_metrics.csv`. `summarize_b.py` turns that into `rl_summary.md`.

The planned JSONL capture in `rl_wrapper.py` never wrote anything, because `wandb.init` replaces `wandb.log` after the patch. Reading the offline `.wandb` files directly worked instead. I made no changes to the repo; the worktree only has the untracked `data` symlink and the `outputs/` folder.

I did not look for the cause of the non-reproducibility, or run lr 3e-4 for 25 epochs. Every RL number comes from a single eval window (EUNL 2023–2024), so the seed noise above is a lower bound on the real variance.
