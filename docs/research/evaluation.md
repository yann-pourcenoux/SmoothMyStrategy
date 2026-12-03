# Evaluation protocol for SAC ETF allocation: baselines, out-of-sample design, statistics, ablations

## 0. What the current setup already shows

`src/cfg/train_single_ticker.yaml` trains on **SXR8.DE (S&P 500) for 2021–2022** and evaluates on **EUNL.DE (MSCI World) for 2023–2024**.
- **The ETFs are disjoint in name only.** The two funds have a daily correlation around 0.9, so they carry nearly the same exposure.
- **The eval period was a strong bull market.** Buying and holding EUNL in 2023–24 had a Sharpe close to the agent's 1.83. So that Sharpe mostly measures the market, not the agent, and the reward of -0.128 is the honest number: the policy sat partly in cash.
- **The eval curve "peaked early, then declined".** If you watch that curve on the eval split and keep the best epoch, you are selecting on the test set.
- **alpha fell to 0.** All learning rates in that config are 1e-2 (actor, critic and alpha). The usual SAC default is 3e-4 (Haarnoja et al. 2018, https://arxiv.org/abs/1812.05905). A learning rate that high for alpha plausibly explains the entropy collapse.

## 1. Baselines

| Baseline | Why include it | How hard to beat |
|---|---|---|
| **Cash (0%)** | Floor. Shows whether the agent's Sharpe comes from simply not being invested. | Easy on return, hard on drawdown |
| **Buy-and-hold each ETF / cap-weighted proxy** | "Hold the market". This is what your single-ticker run lost to. | **Hard** in bull regimes (2019–21, 2023–24) |
| **1/N, rebalanced daily and monthly; 1/N buy-and-hold (drift)** | DeMiguel, Garlappi & Uppal (2009), "Optimal Versus Naive Diversification", *RFS* 22(5), https://doi.org/10.1093/rfs/hhm075. None of 14 optimisation models beat 1/N consistently out of sample. They estimate mean-variance would need about 3,000 months of data to beat 1/N with 25 assets. | **Hardest in practice.** Your reward is already excess over 1/N, so 0 is the bar. |
| **Inverse volatility / equal risk contribution** | Maillard, Roncalli & Teïletche (2010), "Properties of Equally Weighted Risk Contribution Portfolios", *JPM*, https://doi.org/10.3905/jpm.2010.36.4.060. Kirby & Ostdiek (2012), "It's All in the Timing", *JFQA*, https://doi.org/10.1017/S0022109012000117, show volatility timing beats 1/N net of costs. | **Hard on Sharpe**, especially for a mixed bond/equity ETF set |
| **Minimum variance (shrinkage covariance)** | Ledoit & Wolf (2004), "Honey, I Shrunk the Sample Covariance Matrix", *JPM*. Also the low-volatility anomaly. | High Sharpe, low return. Beats agents on drawdown. |
| **Time-series momentum / trend** (12-month sign, or vol-scaled 1/3/12-month) | Moskowitz, Ooi & Pedersen (2012), "Time Series Momentum", *JFE* 104(2), https://doi.org/10.1016/j.jfineco.2011.11.003. Hurst, Ooi & Pedersen (2017), "A Century of Evidence on Trend-Following Investing", *JPM*, https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing | **Hard in 2022**, when stocks and bonds fell together. An RL agent that uses past-return features is mostly rediscovering this. |
| **Cross-sectional momentum** (top-k by 12-1 month return, monthly) | Jegadeesh & Titman (1993), *JF*, https://doi.org/10.1111/j.1540-6261.1993.tb04702.x | Moderate. High turnover, so costs hit it hard. |
| **Supervised model + rule** (ridge or GBM forecasting next-week return from the agent's own features, then long top-k or softmax weights) | Gu, Kelly & Xiu (2020), "Empirical Asset Pricing via Machine Learning", *RFS*, https://doi.org/10.1093/rfs/hhaa009 | **The most informative control.** If ridge plus top-k matches SAC on the same features, the RL machinery adds nothing. |
| **Random policy (Dirichlet weights)** | Your existing floor | Easy |
| **Untrained network** (the same architecture with seeded random weights, run deterministically) | Separates "architecture prior" from learning. A shared per-ETF actor with a softmax over near-zero logits outputs roughly 1/N, so this mostly checks that training moves you *away from 1/N in a good direction*. | Roughly 1/N |

Run every baseline through the **same environment, the same sampled N-ETF subsets and the same cost model**. Most are only a few lines of weight-producing code. In practice the ones that are hard to beat are **1/N, inverse volatility and buy-and-hold** in trending markets, plus **trend following** in crises.

## 2. Out-of-sample protocol

**Three-way split by time, with embargoes.** Train, then validation (for every choice: hyperparameters, epoch to keep, features), then test (touched once). Between consecutive segments, add an embargo at least as long as the longest feature lookback plus the label/episode horizon, so that no feature window crosses a boundary. Source: López de Prado (2018), *Advances in Financial Machine Learning*, Wiley, chapter 7 on purging and embargo.

**Walk-forward.** Use expanding or rolling windows. Retrain at each fold start and evaluate on the next block. It gives several out-of-sample regimes instead of one, which matters because a single 2-year eval window is one draw from the regime distribution. On your CPU budget, use 3 expanding folds for confirmatory results only.

**Purged k-fold and CPCV.** Combinatorial purged cross-validation (López de Prado 2018, chapter 12) splits the timeline into G groups and tests on every combination of k of them, purging overlaps. That yields many backtest paths and a distribution of Sharpe ratios. The catch for RL is that test groups placed *before* the training data let the agent learn from the future, which is acceptable for estimating factors and dubious for a sequential policy. Use CPCV as a robustness check, not as the main evidence.

**Combining time splits with asset splits.**
- **Split by group, not by ticker.** First group the ETFs by underlying exposure: same index, or return correlation above about 0.9 (SXR8/EUNL/IWDA-type trackers, issuer duplicates). Then assign whole groups to train, val or test. Otherwise "disjoint ETFs" still leaks exposure, as SXR8 to EUNL shows.
- **Stratify the pools by asset class** (equity regions, government and corporate bonds, commodities, sectors) so the pools are comparable.
- **Use a 2×2 design for diagnosis.** Score {train ETFs, held-out ETFs} × {train period, held-out period}. Comparing these cells tells you whether a gap comes from the period, the assets, or both.
- **ETF start dates (2008–2020) make pool membership time-dependent.** ETFs launched after 2018 can only appear in later segments. Fix pool membership once, by group, and allow an ETF to join an episode only when it has data.

**Avoiding test reuse.**
- Gelman & Loken (2013), "The Garden of Forking Paths", http://www.stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf
- Arnott, Harvey & Markowitz (2019), "A Backtesting Protocol in the Era of Machine Learning", *JFDS*, https://papers.ssrn.com/abstract=3275654

In practice:
- Log **every** configuration you try. The count is the N used in the deflated Sharpe ratio (§3).
- Choose the checkpoint on validation only.
- Freeze a protocol file before you run the test.
- Run the test once per final candidate, not once per idea.

**Evaluation variance.** One deterministic rollout on one ETF subset is a single sample. Each epoch, evaluate on a **fixed list of K = 16–32 pre-sampled N-ETF subsets**, identical across arms and seeds. Report the mean and the IQM.

## 3. Statistical rigour

### RL seed variance
- **Henderson et al. (2018)**, "Deep Reinforcement Learning that Matters", AAAI, https://arxiv.org/abs/1709.06560. Two groups of 5 seeds of the *same* algorithm produced significantly different curves. Seeds, implementations and reward scale dominate many reported gains.
- **Colas, Sigaud & Oudeyer (2018)**, "How Many Random Seeds?", https://arxiv.org/abs/1806.08295. Do a power analysis: the number of seeds you need grows with the variance of the effect divided by the effect squared. For moderate effects in continuous control they found 10–20 seeds were needed, and Welch's t-test is unreliable below about 5–10.
- **Agarwal et al. (2021)**, "Deep RL at the Edge of the Statistical Precipice", NeurIPS, https://arxiv.org/abs/2108.13264, with the `rliable` library (https://github.com/google-research/rliable). Report the **interquartile mean (IQM)** across runs, **stratified bootstrap 95% CIs**, **performance profiles** (the distribution of run scores), and **probability of improvement** P(X > Y), a Mann-Whitney-type statistic with a CI. Avoid reporting the max over seeds or the best epoch.
- Patterson et al. (2023/2024), "Empirical Design in Reinforcement Learning", https://arxiv.org/abs/2304.01315. A practical checklist; in particular, tune each baseline as hard as the method.

**Common random numbers.** Let the seed drive episode ETF sampling, start dates and network init. Run arms A and B with seeds 0..S−1, so seed s sees the same data order in both arms. Then analyse the **paired differences** d_s = score_A(s) − score_B(s), using a bootstrap CI on mean(d), a Wilcoxon signed-rank test, or a sign test. Pairing can cut the variance by a large factor. Torch nondeterminism on CPU stays small if you set `torch.manual_seed`, `numpy` seeds and env seeds.

### Finance-specific statistics

**Lo (2002)**, "The Statistics of Sharpe Ratios", *FAJ* 58(4), https://doi.org/10.2469/faj.v58.n4.2453. For IID returns over T periods:

  SE(ŜR) ≈ √((1 + ½·ŜR²) / T)   (SR per period)

For non-normal returns (Mertens 2002; Opdyke 2007):

  Var(ŜR) ≈ (1 − γ₃·ŜR + ((γ₄ − 1)/4)·ŜR²) / T, where γ₃ is skew and γ₄ is non-excess kurtosis.

Annualising: under IID, SR_ann = √q·SR. With autocorrelation ρ_k, Lo's correction is SR_ann = η(q)·SR with η(q) = q / √(q + 2·Σ_{k=1}^{q−1}(q−k)ρ_k).

Rule of thumb for daily data: **SE(annualised SR) ≈ 1/√years**. A 2-year eval gives SE ≈ 0.7, so **1.83 has a 95% CI of roughly [0.4, 3.2]**. That cannot separate the agent from buy-and-hold.

**Probabilistic Sharpe Ratio (PSR).** Bailey & López de Prado (2012), "The Sharpe Ratio Efficient Frontier", *J. Risk*, https://papers.ssrn.com/abstract=1821643:

  PSR(SR*) = Φ( (ŜR − SR*)·√(T − 1) / √(1 − γ₃·ŜR + ((γ₄ − 1)/4)·ŜR²) )

Use per-period (daily) SRs, not annualised ones.

**Deflated Sharpe Ratio (DSR).** Bailey & López de Prado (2014), "The Deflated Sharpe Ratio", *JPM*, https://papers.ssrn.com/abstract=2460551. DSR = PSR(SR₀), where SR₀ is the expected maximum SR among N independent trials with zero true skill:

  SR₀ = √V[{ŜR_n}] · ( (1 − γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) ), with γ ≈ 0.5772 (Euler-Mascheroni).

V is the variance of the SRs across the N configurations you tried. **This is why the registry must record every trial.** Report DSR for the final model, and use N = the number of distinct configurations evaluated on validation.

**Probability of Backtest Overfitting (PBO).** Bailey, Borwein, López de Prado & Zhu (2017), *J. Computational Finance*, https://papers.ssrn.com/abstract=2326253. Using CSCV: split the matrix of returns (T time blocks × N configurations) into halves in every combination. Pick the best configuration in-sample and find its out-of-sample rank. PBO is the fraction of splits where that rank falls below the median. Gort et al. (2022), "Deep Reinforcement Learning for Cryptocurrency Trading: Practical Approach to Address Backtest Overfitting", https://arxiv.org/abs/2209.05559, apply exactly this to DRL agents. It is cheap, because it reuses validation returns you already have.

**Data-snooping tests across many strategies against a benchmark.**
- White (2000), "A Reality Check for Data Snooping", *Econometrica*, https://doi.org/10.1111/1468-0262.00152
- Hansen (2005), "A Test for Superior Predictive Ability", *JBES*, https://doi.org/10.1198/073500105000000063 (less conservative than White's)
- Romano & Wolf (2005) StepM, which says *which* strategies beat the benchmark
- Sullivan, Timmermann & White (1999), *JF*, which applies them to technical rules
- Implementation: the `arch` package (`arch.bootstrap.SPA`, `StepM`)

**Block bootstrap.** Daily returns show volatility clustering, so resample in blocks: the stationary bootstrap (Politis & Romano 1994, *JASA*) with mean block length around 10–20 days. For a paired test of Sharpe differences, use Ledoit & Wolf (2008), "Robust Performance Hypothesis Testing with the Sharpe Ratio", *J. Empirical Finance*, https://doi.org/10.1016/j.jempfin.2008.03.002.

**Two sources of uncertainty.** Seed variance is training randomness; the bootstrap over time is market randomness. Report both: bootstrap within each seed's return series, and resample seeds in an outer loop (a hierarchical bootstrap).

## 4. Ablation methodology

- **One-at-a-time leave-one-out** from the full model is cheap: k + 1 arms. It assumes there are no interactions.
- **Add-one-in** from a minimal model shows standalone value. It understates components that only help together.
- **2^k full factorial, or a 2^(k−p) fractional factorial**, estimates main effects *and* interactions with the same runs. A 2³ factorial with 10 seeds is 80 runs, about 1–1.5 hours wall time if you run 8–16 in parallel with `torch.set_num_threads(1)`. Use a factorial when k ≤ 4. Analyse it with a linear model `score ~ A*B*C + (1|seed)`, or simply effect = mean(high) − mean(low) with paired-seed bootstrap CIs.
- **Group features into blocks** (returns lags, volatility, trend, macro) and ablate blocks, not individual columns.

**Primary metric.** Pick **one** before running.

Primary: **annualised net-of-cost log excess return vs 1/N** (your reward, with costs on both sides), computed on validation, averaged over the K fixed subsets.

Secondary, report always and do not decide on them:
- Sharpe, and Sharpe difference vs 1/N
- Max drawdown
- Annualised turnover
- Excess vs inverse-vol and vs trend
- Calmar ratio

Sharpe alone misleads here, as your run shows: holding cash raises Sharpe and lowers wealth.

**Transaction costs.** Charge c·Σ|w_t − w_{t−1}^drift| on every step, with c = **10 bps** as the base case and a sensitivity check at 0, 5 and 20 bps. Liquid Xetra UCITS ETFs have spreads of a few bps; smaller ETFs are wider. Charge **the 1/N benchmark too**: daily rebalancing is not free, so also show monthly-rebalanced 1/N. Novy-Marx & Velikov (2016), "A Taxonomy of Anomalies and Their Trading Costs", *RFS*, https://doi.org/10.1093/rfs/hhv063, show that costs remove most high-turnover anomalies. If a gain disappears at 10 bps, it is not a gain.

**W&B registry for one developer.**
- `group` = experiment ID, for example `abl-2025-12-feat-vol`. One run per (arm, seed, fold).
- `job_type` ∈ {train, eval-val, eval-test, baseline}.
- `config` holds every hyperparameter, plus `git_sha`, `split_id` and `cost_bps`.
- `tags` = [arm, `"confirmatory"` or `"exploratory"`].
- Keep a `trial_count` table: every config ever scored on validation, which feeds N for the DSR.
- Allow test-split evaluation only for `confirmatory`-tagged runs, enforced in code: the test split loads only with a `--final` flag and an assertion. Log each one into a "test ledger" W&B artifact so reuse is visible.
- Use W&B Sweeps (random or Bayes) for hyperparameter search on validation only, then rerun the winner with fresh seeds. The sweep's best score is biased upward.

## 5. Known critiques of DRL-for-trading work (to avoid)

- **Weak or missing baselines.** Papers often compare only against DJIA or buy-and-hold, with no 1/N, momentum or tuned supervised model.
  - Millea (2021), "Deep Reinforcement Learning for Trading—A Critical Survey", *Data* 6(11), https://doi.org/10.3390/data6110119
  - Critique of benchmarking only against naive baselines: https://arxiv.org/html/2505.07078v1
- **Single seed, single short test window, best checkpoint chosen on the test set.** Henderson 2018; Gort et al. 2022, who argue DRL crypto papers report inflated backtest profits.
- **Survivorship bias.** Universes built from *today's* constituents or listed products.
  - Named by FinRL-Meta as one of three main obstacles: Liu et al. (2022), https://arxiv.org/abs/2211.03107, and https://arxiv.org/abs/2304.13174
  - **This applies to you:** a 100-ETF universe of ETFs still listed today excludes closed or merged ETFs (usually the losers). State it as a limitation, or add delisted ETFs if your data source has them.
- **Look-ahead.**
  - Normalisation or scaling fitted on the full sample
  - Indicators that use t+1 data (FinRL-style turbulence thresholds computed on the full period have been flagged)
  - Trading at the close you used as a feature, instead of at the next open/close
  - Adjusted prices revised after the fact
  - FX: EUR-traded ETFs are fine as long as everything is in EUR.
- **No transaction costs or slippage, and unrealistic rebalancing frequency.**
- **The reward is not what gets reported.** Training on one objective and reporting a flattering different metric.
- **No accounting for the number of trials.** Harvey, Liu & Zhu (2016), "…and the Cross-Section of Expected Returns", *RFS*, https://doi.org/10.1093/rfs/hhv059, argue that a t-stat of about 3 should be the bar under multiple testing.
- **Reviews:** Hambly, Xu & Yang (2023), "Recent Advances in RL in Finance", *Math. Finance*, https://arxiv.org/abs/2112.04553; Pricope (2021), https://arxiv.org/abs/2106.00123.

---

## 6. Prioritised protocol for this repo (CPU budget)

**P0: fix the splits (config only).** The 2008–2020 start dates mean the train pool will be thin before about 2012, so let episodes sample only ETFs with data.

| Split | Period | ETF pool |
|---|---|---|
| Train | 2010-01-01 → 2018-06-30 | ~60% of exposure groups, stratified by asset class |
| Embargo | ≥ max feature lookback + episode length (~3 months for 9-lag features is generous) | none |
| Validation | 2018-10-01 → 2021-12-31 (includes the Q4-2018 sell-off and the COVID crash) | ~20% of groups |
| Embargo | ~3 months | none |
| Test | 2022-04-01 → 2025-latest (2022 stock-bond drawdown, 2023–24 rally) | ~20% of groups, **disjoint by exposure group**, not by ticker |

Extend the existing config validator so it rejects:
- overlapping exposure groups across splits
- date gaps smaller than the embargo
- test-split loading without `--final`

**P0: evaluation harness.**
- K = 32 fixed N-ETF subsets per split, saved to a file, and identical for every arm, seed and baseline.
- Deterministic policy rollouts.
- Costs at 10 bps on agent and benchmarks.
- Log per-subset daily net returns so they can be bootstrapped later.

**P0: baselines in the same environment.** Cash, buy-and-hold (per-ETF average), 1/N daily and monthly, 1/N drift, inverse-vol (60-day), min-variance (Ledoit-Wolf), 12-month TSMOM vol-scaled, top-k 12-1 cross-sectional momentum, ridge forecast → softmax/top-k, random Dirichlet, untrained network. These are deterministic or cheap: run each once per subset (random policy: 10 seeds).

**P1: seeds and parallelism.**
- Run with `torch.set_num_threads(1)` and 12–14 runs in parallel on 16 cores. Expect roughly 15–25 min of wall time per batch of runs, depending on single-thread slowdown; measure it.
- **Screening:** 5 seeds per arm, to kill obvious losers.
- **Confirmatory:** 10 seeds per arm, more if the paired-difference CI is borderline. Colas 2018 suggests 10–20.
- Seeds are paired (common random numbers) across arms.

**P1: checkpoint selection.** Either a fixed epoch budget, or the best epoch on **validation** IQM. Never touch the test split. Report the full validation curves (IQM ± CI over seeds).

**P1: fix the alpha collapse first.** Use 3e-4 learning rates and/or a fixed alpha or a target-entropy floor. Otherwise every ablation is measuring optimiser instability.

**P2: metrics per arm.**
- Primary: IQM over seeds of annualised net excess log return vs 1/N (daily-rebalanced, cost-charged), on validation.
- Secondary: Sharpe and Sharpe difference vs 1/N with Lo/Mertens SE, max drawdown, turnover.
- Shown with rliable stratified-bootstrap 95% CIs and performance profiles.

**Decision rule: "X helps" on validation, all must hold.**
1. The paired mean difference in the primary metric (X − base, over 10 seeds × 32 subsets, hierarchical block bootstrap with ~20-day blocks over days and resampling over seeds) has a **95% CI above 0** at 10 bps.
2. **P(improvement) ≥ 0.6**, with the lower CI bound above 0.5 (rliable).
3. The gain survives at 20 bps.
4. Max drawdown is no more than 2 percentage points worse.
5. When testing m features at once, apply Holm-Bonferroni across the m comparisons.

**Final claim, once, on test.**
- Freeze the config.
- Run 10 fresh seeds on the test split.
- Report against all baselines:
  - the excess and its CI
  - DSR, with N = the total number of configurations ever scored on validation, taken from the W&B trial ledger
  - Hansen SPA p-value of the agent vs the baseline set (`arch`)
  - PBO from the validation return matrix
- Claim "beats 1/N" only if the SPA test rejects at 5% and DSR > 0.95. Otherwise report it as a null result.

**P3 (optional): walk-forward robustness.** Use 3 expanding folds with test years 2020, 2022 and 2024. Run them only for the final model and the best two baselines, because they cost about 3× compute.

---

I verified only four citations by web search; the rest are from memory, so check DOIs and SSRN IDs before you cite them formally. The parallel-throughput figures are estimates, not measured. The biggest practical risks are the same-exposure leak between SXR8 and EUNL, and survivorship bias in the 100-ETF universe, which could inflate every result, baselines included.
