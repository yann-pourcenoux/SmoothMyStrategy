# Research audit: features, models and evaluation (December 2026)

An assessment of how the model's features are built, how to add and measure more, which model types to try, and how to measure all of it properly. It ends with a plan, tracked as GitHub issues under the roadmap issue #39.

| File | Content |
|---|---|
| [features.md](features.md) | Feature families and their evidence, feature hygiene, how to measure feature importance, features to add first |
| [architectures.md](architectures.md) | CNN, LSTM, Transformer, attention across ETFs; how to combine models; TorchRL integration; experiment ladder |
| [evaluation.md](evaluation.md) | Baselines, out-of-sample protocol, seed statistics, Sharpe-ratio statistics, ablation design |
| [feature_screen.md](feature_screen.md) | Supervised screen of candidate features on the train pool (#60) |
| [phase1/](phase1/README.md) | Phase 1 baseline result: the default config over 10 seeds against the baselines (#41) |
| [empirical/](empirical/README.md) | Measured on this repo: baselines, RL seed noise, feature predictability; scripts to rerun them |

The three research reports were written by research agents from the literature. About half of their citations were checked by web search; verify a citation before relying on it.

## What exists today

- **Data:** 100 EUR-traded ETFs, daily OHLCV and `adj_close` from Yahoo, starting between 2008 and 2020 (`data/etfs_eur.parquet`).
- **Features:** only `log_return_k = log(adj_close_t / adj_close_(t-k))` for k = 1..9, built by the name registry in `src/data/features.py`. The model sees them after a running normalisation shared across ETFs, plus its portfolio weights. Date columns, open/high/low/volume and `filled` are loaded into the env state but never reach the model.
- **Model:** SAC with a shared per-ETF MLP actor and critic, and mean-pooled context across ETFs (`src/rl/models.py`). It has no time window and no memory.
- **Reward:** daily log growth minus the log return of a daily-rebalanced equal-weight (EW) portfolio of the episode's ETFs. Reward 0 means "as good as EW".
- **Evaluation:** one deterministic rollout per epoch, on ETFs and a period disjoint from training. Logs reward and Sharpe. There are no transaction costs and the only baseline is a random buyer.

## What we measured

On the single-ETF eval (EUNL, 2023–2024), where reward 0 = holding EUNL fully invested:

| Strategy | Reward | Sharpe |
|---|---|---|
| Hold EUNL, fully invested | 0.000 | 1.83 |
| Never trade from the env's start (50% cash) | -0.178 | 1.82 |
| All cash | -0.394 | – |
| RL, 5 seeds × 10 epochs, last epoch | -0.091 ± 0.078 | 2.14 |
| RL, 5 seeds × 25 epochs, last epoch | -0.173 ± 0.146 | 1.98 |
| RL, all learning rates 3e-4, 6 seeds × 10 epochs | -0.208 ± 0.113 | 1.77 |

- Only 8% of logged eval epochs beat holding the ETF.
- Sharpe looks better than buy-and-hold because Sharpe does not penalise sitting in cash.
- On 10 ETFs in 2022–2024, no classic strategy beat daily EW: inverse-vol and both momentum strategies lost 7–12% against it.
- **Features:** `log_return_1..9` predict next-day returns weakly (rank IC −0.02 to +0.01), and the effect fades between 2010–19 and 2020–24. Only long-horizon momentum (12-1, and 3–12 months) is positive in both periods (IC +0.016 / +0.029, t = 2.6 / 3.6).

Details and caveats: [empirical/README.md](empirical/README.md).

## Findings

| # | Finding | Issue |
|---|---|---|
| 1 | Eval and reset start partly in cash: 1/(N+1) of the money. Never trading scores -0.178 | #45 |
| 2 | The same seed gives a different run. Likely the replay buffer `prefetch` threads sharing the global RNG | #46 |
| 3 | No untouched test set: the eval split is used to watch and to judge | #47 |
| 4 | Near-duplicate ETFs on both sides of the split (SXR8/EUNL ≈ 0.97 correlation) | #48 |
| 5 | SAC's entropy weight alpha collapses at learning rate 1e-2 | #49 |
| 6 | Default experiment: ~500 days of one ETF, each replayed ~1000 times | #50 |
| 7 | Features cover only the last 9 days and are highly collinear | #51 |
| 8 | No transaction costs | #52 |
| 9 | Sharpe is the headline metric but rewards sitting in cash | #53 |
| 10 | One eval rollout on one ETF set; noise larger than feature effects | #54 |
| 11 | Baselines are not run next to RL runs | #55 |
| 12 | Open/high/low are not dividend-adjusted; 8.6% of rows are stale quotes | #56 |
| 13 | Unused date columns travel through env state and replay buffer | #57 |
| 14 | Trades fill at the close the agent just observed (undocumented) | #58 |

## Research in one page

**Features** ([features.md](features.md)):
- **Strong evidence:** momentum and trend at 1–12 months, both per ETF and relative to other ETFs; realised volatility.
- **Redundant transforms of past returns:** RSI, MACD and moving-average crossovers.
- **Weak:** volume, macro variables as return predictors, short-term reversal for ETFs.
- **Make features scale-free:** divide returns by each ETF's own volatility, so one shared model fits bond and equity ETFs.
- **Measure cheaply first:** a supervised screen (rank IC, purged walk-forward ridge with clustered importance), then RL ablations with paired seeds, then attribution as a diagnostic.

**Architectures** ([architectures.md](architectures.md)):
- **At daily frequency with small data, shallow networks on good features win** (Gu, Kelly & Xiu 2020; DLinear 2023).
- **Most promising upgrade:** self-attention across ETFs, which keeps the ETF-agnostic design.
- **Time-window encoders** (CNN, then GRU or Transformer) come after a flat-MLP window test shows the raw path carries information.
- **Combine models** as encoder → mixer → head, plus forecast features, a critic ensemble and seed ensembles.
- **TorchRL pitfall:** a shared actor/critic encoder is trained by the actor only.

**Evaluation** ([evaluation.md](evaluation.md)):
- **Equal weight (1/N) is the hardest benchmark.**
- **Splits:** train, validation and test by time, with gaps between them, and ETFs split by exposure group.
- **Seeds:** 5–10 paired seeds; report IQM, bootstrap CIs and probability of improvement.
- **Final claim:** deflated Sharpe ratio, Hansen SPA test, probability of backtest overfitting.
- **Costs:** charge them before trusting any gain.

## Plan

Roadmap: #39. Each phase is blocked by the one before it.

**Phase 0: make measurement trustworthy** (#40):
- reproducible seeds: #46
- start fully invested: #45
- transaction costs: #52
- train / validation / test splits: #47
- exposure-group split: #48
- metrics: #53
- K fixed eval subsets: #54
- baselines in the loop: #55
- multi-ETF default experiment: #50
- stable alpha: #49
- paired-seed comparison script: #59

**Phase 1: baseline result** (#41): the current model, 10 seeds, against the baselines on validation. Every later change is compared with this.

**Phase 2: features** (#42):
1. Supervised screen: #60
2. Implement volatility-scaled segments: #51
3. Fix OHL adjustment and the stale flag: #56
4. Ablations, in order:
   - segments vs `log_return_1..9`: #61
   - volatility level and term structure: #62
   - cross-sectional momentum: #63
   - beta and correlation: #64
   - drawdown: #65
5. Attribution diagnostics: #66

Adopt a group only if the paired 95% CI of the excess-return gain is above 0 at 10 bps.

**Phase 3: architecture** (#43):
1. Stability: #67
2. Encoder/mixer/head refactor: #68
3. Attention mixer: #69
4. Time window with a flat MLP: #70
5. Forecast features or auxiliary head: #71
6. CNN/TCN: #72
7. GRU or patch Transformer: #73

**Phase 4: final claim** (#44): one run on the untouched test split, with the deflated Sharpe ratio, the SPA test and the probability of backtest overfitting.

Not tied to a phase: unused date columns #57, document the fill-at-close assumption #58.

## Not checked

- **Reproducibility cause:** the `prefetch` explanation for #46 was inferred from the code, not tested.
- **Long runs:** no 25-epoch run at learning rate 3e-4.
- **Other code paths:** nothing on `WeightActionEnv` (DCA) or the quant evaluation path.
- **Single eval window:** every RL number comes from one eval window, so the true variance is larger.
