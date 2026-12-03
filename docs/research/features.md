# Features for a shared per-ETF SAC allocator: evidence, hygiene and how to measure what helps

Research report (December 2026). Quick checks on `data/etfs_eur.parquet` changed some of the advice:

- **Stale prices.** On 8.6% of rows, high equals low and volume is 0, which means the price did not trade that day. For some ETFs the rate is 25–40% (XESP.DE 41%, IS0L.DE 36%, H4ZT.DE 32%, IUSB.DE 25%).
- **Unadjusted OHL.** `adj_close != close` on 46% of rows. Open, high and low are not dividend-adjusted, so they must be rescaled by `adj_close/close` before you mix them with adj_close.
- **Near-duplicate ETFs.** Several pairs move almost identically: EUNL/VWCE at a daily-return correlation of 0.994, IS3Q/VWCE 0.973, SXR8/VWCE 0.973, SXRV/XDWT 0.967. If one of a pair lands in the train set and the other in eval, the "disjoint ETF" split leaks. They also inflate cross-sectional statistics.
- **Short histories.** The median ETF starts in 2011 and the latest in December 2020. A 252-day lookback costs those ETFs a year of samples.

---

## 1. Which feature families have evidence (days to months)

**Strong evidence**

- **Time-series momentum or trend.** An asset's own past return over 1 to 12 months predicts its next month, then partly reverses over longer horizons. This was shown across 58 futures markets in equity, bonds, FX and commodities (Moskowitz, Ooi & Pedersen, *Time Series Momentum*, JFE 2012, https://econpapers.repec.org/RePEc:eee:jfinec:v:104:y:2012:i:2:p:228-250; data at https://www.aqr.com/library/data-sets/time-series-momentum-original-paper-data). Hurst, Ooi & Pedersen (*A Century of Evidence on Trend-Following Investing*, JPM 2017) extend it back about 100 years. The signal is the return divided by ex-ante volatility, and the positions are vol-scaled.
- **Cross-sectional momentum.** Assets with high past returns relative to their peers keep outperforming them. This holds for stocks (Jegadeesh & Titman, JF 1993) and, more relevant here, for industries, countries and asset classes (Moskowitz & Grinblatt, *Do Industries Explain Momentum?*, JF 1999; Asness, Moskowitz & Pedersen, *Value and Momentum Everywhere*, JF 2013). The usual window is "12-1": the last 12 months excluding the most recent month. Novy-Marx (*Is Momentum Really Momentum?*, JFE 2012) finds the 12-to-7-month segment carries most of it. Momentum has crash risk in rebounds after bear markets, and scaling by volatility helps (Daniel & Moskowitz, *Momentum Crashes*, JFE 2016; Barroso & Santa-Clara, *Momentum Has Its Moments*, JFE 2015). Your reward is excess return over an equal-weight portfolio, so this cross-sectional family matches your objective most directly.
- **Realised volatility.** Volatility is highly persistent and easy to forecast. HAR models built from 1-, 5- and 22-day realised vol work well (Corsi, JFEc 2009). Whether high vol predicts lower returns is weaker and contested: Moreira & Muir (*Volatility-Managed Portfolios*, JF 2017, https://www.nber.org/papers/w22208) found alpha, but Cederburg et al. (JFE 2020) found volatility-managed versions won in only 53 of 103 equity portfolios. Volatility still matters directly to you. Your reward is log growth, and expected log growth is roughly μ − σ²/2, so variance sits inside the objective.
- **Pooled machine-learning evidence.** Gu, Kelly & Xiu (*Empirical Asset Pricing via Machine Learning*, RFS 2020, https://www.nber.org/papers/w25398) find that across all their models the top predictors are variations of momentum, liquidity and volatility.

**Moderate evidence**

- **Distance from the 52-week high,** a drawdown-type measure. Evidence is for stocks (George & Hwang, JF 2004) and largely overlaps with momentum.
- **Beta and low-volatility effects** (Frazzini & Pedersen, *Betting Against Beta*, JFE 2014; Ang et al., JF 2006). For you, beta and correlation are more useful as risk information: they tell the agent what diversification it gets.
- **Range-based volatility estimators** (Parkinson, J. Business 1980; Garman & Klass, J. Business 1980; Rogers & Satchell 1991; Yang & Zhang, J. Business 2000). They are 5 to 8 times more statistically efficient than close-to-close variance when the OHLC data is clean. Yours is not clean (see the stale-price check above), so expect most of that gain to disappear for illiquid tickers.
- **Calendar effects at turn of month.** Equity returns concentrate around month-end (McConnell & Xu, FAJ 2008; Etula et al., *Dash for Cash*, RFS 2020). This is a market-level effect, so it only helps if the agent can move to cash.
- **Technical indicators combined with macro** for the overall equity premium (Neely, Rapach, Tu & Zhou, *Forecasting the Equity Risk Premium: The Role of Technical Indicators*, Mgmt Sci 2014, https://econpapers.repec.org/RePEc:inm:ormnsc:v:60:y:2014:i:7:p:1772-1791). Their finding is that technical signals catch peaks and macro signals catch troughs.

**Weak evidence or folklore for your setting**

- **Short-term reversal at 1 day to 1 month.** This is a stock-level effect largely driven by liquidity and bid-ask bounce. For diversified index ETFs it is weak and often reversed: industries show momentum even at 1 month (Moskowitz & Grinblatt 1999). In your data, an apparent "reversal" at 1 to 5 days is more likely the stale-price artefact: zero-volume days followed by a catch-up move.
- **Macro and regime variables as return predictors.** Most fail out of sample (Welch & Goyal, RFS 2008). They are better at predicting volatility and regime than return.
- **Volume and turnover.** ETF volume on one Yahoo venue (Xetra) is a poor proxy for real liquidity, because a lot of trading is off-exchange or RFQ and fund creation/redemption happens elsewhere. In your data, 8% of rows have zero volume.
- **RSI, CCI, ADX, stochastics.** There is little evidence these add anything beyond returns and vol. Apparent technical-rule profits largely disappear after controlling for data snooping (Sullivan, Timmermann & White, JF 1999). Park & Irwin (J. Econ. Surveys 2007) review the mixed record.
- **The "turbulence index"** (Kritzman & Li, FAJ 2010) is a Mahalanobis distance of today's returns from history. It is a risk-regime signal, not an alpha.

**Redundant transforms of past returns**

- **Moving-average crossovers and MACD** are linear weighted sums of past returns. They are equivalent to time-series momentum with a particular weighting scheme (Bruder et al., *Trend Filtering Methods for Momentum Strategies*, 2011; Levine & Pedersen, *Which Trend Is Your Friend?*, FAJ 2016, https://research.cbs.dk/en/publications/which-trend-is-your-friend/).
- **RSI** is a bounded nonlinear function of the up and down moves in about the last 14 days, so it is roughly the short-horizon return divided by vol.
- An MLP that receives volatility-normalised multi-horizon returns can represent all of these. Add one only to compare with published results (Lim et al. use MACD).

**Free macro and regime data, and how to align it**

- **FRED** (https://fred.stlouisfed.org, free API key):
  - `VIXCLS` (VIX)
  - `DGS10`, `DGS2`, `T10Y2Y` (US yields and term spread)
  - `BAMLH0A0HYM2` (US high-yield spread)
  - `BAMLHE00EHYIOAS` (euro high-yield spread)
  - `DTWEXBGS` (broad dollar index)
- **ECB Data Portal** (the former SDW, https://data.ecb.europa.eu): €STR, the euro-area AAA yield curve (`YC` dataset), EURIBOR.
- **Yahoo:** `^VIX`, `^TNX`, `^STOXX50E`. VSTOXX is better taken from stoxx.com; Yahoo's coverage of it is unreliable.

**Look-ahead trap.** Xetra closes at 17:30 CET; New York closes at 22:00 CET; FRED H.15 yields and €STR are published the next day. Data stamped with date *t* from US markets or the ECB is therefore *not* known at the Xetra close on day *t*. Lag every non-Xetra series by one business day.

---

## 2. Feature hygiene for this setup

**Your current features are one 9-day window in a collinear basis.**

- Your 9 cumulative returns are an exact linear re-expression of the last 9 daily returns: `r_{t-j} = LR_{j+1} − LR_j`.
- Neighbouring features have correlation of about √(k/(k+1)), which is above 0.94 for k ≥ 8.
- So the observation contains no information beyond 9 days. The documented effects live at 1 to 12 months, and you are missing them.
- The collinearity hurts attribution more than learning: an MLP can undo an invertible linear map, but importance scores spread or vanish across correlated copies.

**Fix: use geometric horizons, either as non-overlapping segments or as vol-normalised cumulative returns.**

- **Segments** (my recommendation): (0,1], (1,5], (5,21], (21,63], (63,126], (126,252] days.
  - Segments are close to orthogonal under weak autocorrelation, which makes importance scores clean.
  - They also contain the "skip the last month" structure of 12-1 momentum for free.
- **Cumulative alternative** (Lim et al.): 1, 21, 63, 126, 252 days. Neighbouring correlations of about √(21/63) ≈ 0.58 are tolerable.
- **Very short histories.** With a 2020 start, either cap the horizons at 126 days or add a validity mask feature, rather than dropping those rows.

**Scale-free features are what make a shared model work.** Today a single running mean and std is shared across ETFs, so a 5% move means "huge" for a bond ETF and "normal" for an emerging-market ETF. Divide each return by the ETF's own ex-ante vol, `z = r_{a,b} / (σ_t·√(b−a))`, as both Lim et al. and Zhang et al. do. Clip to ±5.

- Sirignano & Cont (*Universal Features of Price Formation*, QF 2019, https://arxiv.org/abs/1803.06917) show that one pooled model generalises to stocks it was not trained on, which supports your ETF-agnostic design.
- Log vol itself is a legitimate cross-ETF characteristic; it effectively tells the model the asset class. Give it as `log σ` and let the running normaliser handle it.
- Freeze the running statistics after training. Your test suggests the eval normaliser is already frozen.

**Cross-sectional versus time-series normalisation.**

- **Time-series (own-vol) normalisation** answers "is this ETF trending?"
- **Cross-sectional normalisation** answers "is it trending more than the others in this episode?"
- Your reward is excess over equal-weight, so the second question is the one that pays.
- Mean-pooling already gives the network the cross-sectional mean, but not the dispersion. Add an explicit cross-sectional z-score for 2–3 momentum segments: `(z_i − mean_N z) / (std_N z + ε)`, computed over the N ETFs in the episode.
- With small N (fewer than about 10), z-scores beat ranks; ranks are too coarse. Ranks are fine for the supervised checks over all 100 ETFs.
- Caveat: the feature then depends on which ETFs were sampled into the episode. Since you resample every episode, that acts as augmentation, which is fine.

**Look-ahead hygiene.**

- **Truncation test.** For each feature and random dates *t*, the value computed on data cut off at *t* must equal the value computed on the full history. This catches centred windows, `bfill`, and full-sample normalisation.
- **Lag rule.** Non-Xetra data must be lagged one day.
- **Stale prices.** Prices on zero-volume or forward-filled days are not prices you could have traded at. Add a stale flag, or exclude those days when computing the 1-day features. Otherwise the agent can learn to trade on stale quotes, which does not work live.

**Raw sequences versus handcrafted summaries.** With roughly 3,000 days × 100 ETFs, very noisy labels and RL on top, use summaries. EIIE and DLPO fed in raw 50-step windows. DLPO's own sensitivity analysis found that the most recent observations always contributed most, which suggests a shorter lookback would have sufficed. Jiang, Kelly & Xiu (*(Re-)Imag(in)ing Price Trends*, JF 2023) do get value from raw price images, but with supervised learning on millions of stock-days. That is not your data regime.

---

## 3. How to measure which features help (cheapest and most reliable first)

**(a) Supervised proxies (minutes on a CPU, decoupled from RL)**

- **Target.** Forward excess log return over the cross-sectional equal-weight average at h = 1, 5 and 21 days. This mirrors your reward.
- **Rank IC.** Each day, compute the Spearman correlation across ETFs between the feature and the forward return. Report:
  - mean IC
  - ICIR = mean / std
  - a t-stat using Newey-West with lag h−1, because h > 1 targets overlap
  - IC decay across h = 1, 5, 21 (Grinold & Kahn, *Active Portfolio Management*, 1999)
- **Breadth caveat.** Deduplicate or cluster near-identical ETFs first. Otherwise the effective breadth, and with it the t-stats, are inflated.
- **What numbers to expect.** This is a practitioner rule of thumb, not a published result: a good daily cross-sectional IC is about 0.01–0.03. A daily IC above 0.1 almost certainly means a bug or look-ahead.
- **Time-series IC** (pooled feature vs own forward return, per ETF) is a separate check for the market-timing value of a feature.
- **Pooled model.** Fit a ridge regression and a gradient-boosted tree model using walk-forward CV with purging (drop training samples whose label window overlaps the test fold) and an embargo of at least h days (López de Prado, *Advances in Financial Machine Learning*, Wiley 2018, ch. 7). Then compute:
  - MDA (permutation importance on out-of-sample folds)
  - SFI (single-feature models), which is immune to substitution between correlated features
  - Clustered MDA: cluster features by |Spearman correlation| and permute whole clusters (López de Prado, *Machine Learning for Asset Managers*, CUP 2020). This addresses "collinearity hides importance."
- **Dependencies.** The repo has torch but neither sklearn nor lightgbm. A ridge model or a small MLP in torch is enough; don't add a dependency for this.
- **Multiple testing.** With 15 candidates, one will pass p < 0.05 by luck. Require |t| > 3 (Harvey, Liu & Zhu, *…and the Cross-Section of Expected Returns*, RFS 2016) and agreement across h and across sub-periods.

**(b) RL ablations (expensive; only for groups that pass (a))**

- RL seed variance is large compared to feature effects. Henderson et al. (*Deep RL That Matters*, AAAI 2018, https://arxiv.org/abs/1709.06560) show that seed changes alone produce statistically different results. Colas et al. (*How Many Random Seeds?*, 2018, https://arxiv.org/abs/1806.08295) give the power analysis.
- **Design:**
  - Add one group at a time to the baseline; leave-one-group-out only at the end.
  - Run at least 5, ideally 10, seeds per arm.
  - Use paired seeds: the same seed controls network init and the training episode sampler in both arms. This is a common-random-numbers design and removes much of the variance.
  - Evaluate on one fixed set of validation episodes.
- **Reporting.** Report the paired difference in annualised excess log growth and in the Sharpe ratio of the excess return, using the interquartile mean (IQM) and bootstrap confidence intervals (Agarwal et al., *Deep RL at the Edge of the Statistical Precipice*, NeurIPS 2021, https://arxiv.org/abs/2108.13264).
- Touch the held-out test split once, at the very end.

**(c) Post-hoc attribution on the trained actor (cheap; diagnostic only)**

- **Cross-sectional shuffle permutation.** Within each date, permute a feature group across the ETFs. Shuffling within a date keeps that date's distribution and the time structure intact. Naive permutation across time breaks both and forces the model to extrapolate (Hooker, Mentch & Zhou, *Unrestricted Permutation Forces Extrapolation*, 2021, https://arxiv.org/abs/1905.03151). Measure two things:
  1. the change in actions (L1 distance between weight vectors)
  2. the change in eval excess return
- **Integrated gradients** (Sundararajan et al. 2017, https://arxiv.org/abs/1703.01365) with a zero baseline, which equals the normalised mean. This is about 10 lines of torch autograd.
- **Skip SHAP.** Kernel SHAP is costly and adds little here (Lundberg & Lee 2017, https://arxiv.org/abs/1705.07874).
- **Caveat.** Attribution shows what the policy *uses*, not what *helps*. A policy can lean heavily on a feature that is just noise.

---

## 4. What DRL portfolio papers report about features

- **EIIE** (Jiang, Xu & Liang 2017, https://arxiv.org/abs/1706.10059). Inputs per asset are close, high and low, each divided by the latest close, over 50 periods of 30 minutes on crypto. Volume was used only to pick which assets to include. There was no feature ablation. The shared per-asset "identical independent evaluator" design is the ancestor of yours.
- **Deep RL for Trading** (Zhang, Zohren & Roberts 2020, https://arxiv.org/abs/1911.10107). Inputs:
  - normalised close
  - returns over 1, 2, 3 and 12 months, each divided by σ·√horizon, with σ an EWMA std using a 60-day span
  - MACD normalised by the 63-day price std and then by its own 252-day std
  - 30-day RSI
  - a 60-step window of all of these

  The reward is vol-scaled and includes costs. There is no per-feature ablation.
- **Deep Momentum Networks** (Lim, Zohren & Roberts 2019, https://arxiv.org/abs/1904.04912). Inputs are vol-normalised returns over 1 day, 1, 3, 6 and 12 months plus MACD at three time scales, optimised directly for Sharpe. They report more than 2× Sharpe over classic trend before costs, and the edge shrinks quickly at a few basis points of cost. The Momentum Transformer (Wood et al. 2021, https://arxiv.org/abs/2112.08534) keeps the same feature set. This set has become a de facto standard.
- **Deep Learning for Portfolio Optimisation** (Zhang, Zohren & Roberts 2020, https://arxiv.org/abs/2005.13665). Four index ETFs (VTI, AGG, DBC, VIX) with only close prices and daily returns over 50 days. Their sensitivity analysis found the most recent observations dominate.
- **FinRL** (Liu et al. 2020, https://arxiv.org/abs/2011.09607). Inputs are MACD, RSI, CCI and ADX plus the turbulence index. These are mostly redundant indicators, and the paper has no ablation.
- **Critiques.** Velay et al. (*Benchmarking Robustness of DRL Approaches to Online Portfolio Management*, 2023, https://arxiv.org/abs/2306.10950) report:
  - poor reproducibility
  - comparisons made against weak baselines
  - most DRL agents were not robust and generalised poorly
  - some agents output the same weights regardless of the market and still looked good in validation

  Several theses find no statistically significant win over 1/N.
- **Takeaway.** No DRL portfolio paper offers credible evidence on which features matter. The credible feature evidence comes from supervised and empirical asset pricing, which is why step (a) comes first.

---

## 5. Features to add first, in priority order

Notation:
- `p` = log adj_close
- `r_t = p_t − p_{t−1}`
- `σ_t` = EWMA std of `r` with span 60, computed using data up to *t*
- `seg(a,b) = p_{t−a} − p_{t−b}`

| # | Feature | Formula | Evidence and reason |
|---|---|---|---|
| 1 | **Vol-normalised segment returns** (replace `log_return_1..9`) | `seg(a,b) / (σ_t·√(b−a))` for (0,1),(1,5),(5,21),(21,63),(63,126),(126,252), clipped to ±5 | **Strong.** Time-series and cross-sectional momentum, Lim et al.; scale-free; close to orthogonal |
| 2 | **Log vol level** | `log σ_t` (and/or `log σ^{(21)}_t`) | **Strong** for vol forecasting; σ² is inside a log-growth reward; implicitly identifies asset class |
| 3 | **Vol term structure** | `log(σ^{(21)}_t / σ^{(252)}_t)` | **Moderate.** HAR persistence plus vol-managed timing; scale-free |
| 4 | **Cross-sectional z-score of momentum** | z-score across episode ETFs of features #1 for (21,63), (63,126), (126,252) | **Strong.** Cross-sectional momentum across asset classes and industries; matches the excess-over-equal-weight reward |
| 5 | **Beta to the episode equal-weight portfolio** | `cov_63(r_i, r_EW) / var_63(r_EW)` | **Moderate.** Risk and diversification information; low-beta evidence |
| 6 | **Correlation to the equal-weight portfolio** | `corr_63(r_i, r_EW)` | **Moderate.** Tells the agent how much diversification each ETF adds; bounded and scale-free |
| 7 | **Drawdown from 252-day high** | `(p_t − max_{t−252..t} p) / (σ_t·√252)` | **Moderate** (52-week-high effect, stocks); partly redundant with #1, so check SFI vs MDA |
| 8 | **Stale or no-trade flag** | `1[volume_t = 0 or high_t = low_t]`, plus share of no-trade days over the last 21 | **Data hygiene, not alpha.** Stops the agent learning stale-price artefacts |
| 9 | **Garman-Klass vol** (adjust OHL first) | `σ²_GK = 0.5·ln(H/L)² − (2ln2−1)·ln(C/O)²`, EWMA span 21, then `log(σ_GK / σ_t)` | **Moderate.** More efficient estimator, but your OHLC is stale on ~9% of days; gate on IC |
| 10 | **Market context** (shared, lagged 1 day; goes into the pooled context, not per ETF) | `log VIX_{t−1}`, `Δ_21(log VIX)`, `T10Y2Y_{t−1}`, `Δ_21 HY OAS` | **Weak** for returns, **moderate** for regime and vol; only useful if cash is in the action space |
| 11 | **Turn-of-month** | `1[within last 1 or first 3 trading days of month]` | **Moderate** in equities; market-level, so only useful with cash |

Leave out (redundant or weak): RSI, MACD, SMA crossovers, CCI, ADX, raw volume, the turbulence index.

## 6. Evaluation protocol (one CPU, one developer)

1. **Before anything else.**
   - Cluster ETFs with daily-return correlation above 0.95 and keep each cluster entirely on one side of the train/eval split.
   - Add the truncation unit test for look-ahead.
   - Lag all non-Xetra series by one day.
2. **Screening (about an hour).** On the training ETFs and training period only:
   - daily rank IC and ICIR at h = 1, 5, 21, with Newey-West t-stats
   - purged and embargoed walk-forward ridge or small MLP, with SFI and clustered MDA
   - keep feature groups with |t| > 3 at two or more horizons and a stable sign in both halves of the training period
3. **RL confirmation (hours to days).**
   - Start from a new baseline: feature #1 alone, compared against your current 9 cumulative returns.
   - Add one group at a time: {2, 3}, then {4}, then {5, 6}, then {7}.
   - 5 paired seeds first, rising to 10 if the confidence interval straddles zero.
   - Fixed validation episodes; report IQM and bootstrap confidence intervals of the paired excess-log-growth difference.
   - Adopt a group only if the interval excludes 0.
4. **Diagnosis.** Cross-sectional shuffle permutation and integrated gradients on the final actor, to confirm it uses what passed and is not relying on stale-price flags.
5. **Final.** Run the held-out test once and report a deflated Sharpe ratio (Bailey & López de Prado, JPM 2014) that counts every configuration you tried.

I did not check the action space, so I don't know whether cash is an allocatable asset. Features #10 and #11 only matter if it is. I took DOIs and URLs for papers I did not fetch from memory, so verify them before citing. The IC magnitude in section 3(a) is a practitioner rule of thumb, not a published figure. The biggest risk is that duplicate ETFs crossing the train/eval split and trading on stale prices would make backtests look better than they are, whatever features you add.
