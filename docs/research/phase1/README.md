# Phase 1: baseline result (December 2026)

The reference every Phase 2 and Phase 3 change must beat (issue #41).

## Setup

- **Config:** `train_multi_etf` at commit `9bddee4`, unchanged.
  - Train pool of 45 ETFs over the train split (2010-01-01 to 2018-06-30), in 504-day episodes of 5 ETFs.
  - Features `log_return_1..9`; fixed alpha 0.05; learning rates 3e-4.
  - 25 epochs of 1000 updates.
- **Evaluation:** validation pool (22 ETFs) over the validation split (2018-10-01 to 2021-12-31), on 16 fixed subsets of 10 ETFs.
- **Costs:** 0 bps (owner decision: costs come later).
- **Seeds:** 0 to 9, one torch thread each, all in parallel on a 16-core CPU, about 2.5 h wall clock.
- **Metric:** `eval/excess_log_return_ann`, the annualised log return in excess of daily-rebalanced equal weight. 0 = as good as equal weight.
- **Baselines:** evaluated on the same split, subsets and costs.
- **To reproduce,** from the repo root:
  - `uv run python docs/research/phase1/phase1_run.py <out_dir>` to train;
  - `uv run python docs/research/phase1/phase1_analyse.py <out_dir>` to produce the tables below.

## Result

- **The trained agent is indistinguishable from equal weight.**
  - Last-epoch excess return: mean +0.0016, IQM -0.0037, std 0.038.
  - Bootstrap 95% CI of the mean over seeds: [-0.020, +0.025].
  - Only 4 of 10 seeds end above 0.
- **It does worse than the best simple baseline.** Top-3 cross-sectional momentum scores +0.029. The RL − momentum difference has a 95% CI of [-0.048, -0.004]. This is one comparison on validation, not a confirmed result.
- **It trades enormously.** Annual turnover is about 89× the portfolio, against 1.6× for daily equal weight and 5.9× for monthly top-3 momentum. At 10 bps that is roughly 9% a year in costs, so with realistic costs this agent would lose heavily. It moves a lot of weight back and forth without being rewarded for it.
- **Lower drawdown, a bit higher Sharpe.** Max drawdown is -0.28 against -0.35 for equal weight, and Sharpe is 0.92 against 0.85. That fits partial cash holdings, not stock-picking skill. (These Sharpe ratios were annualised with 365 periods, the quantstats default, before #101. With 252 trading days, multiply them by 0.83.)
- **Learning curve.** The IQM across seeds stays below 0 until about epoch 14, then sits around 0 to +0.015 for epochs 15–23 before dropping back at epoch 24. Training longer might help a little; it is within noise.
- **Picking the best epoch per seed on validation** gives an IQM of +0.050. That is optimistic selection on the validation split, not a result. It only shows how much a checkpoint rule could flatter the numbers.

## What this means for Phase 2 and 3

- **The bar to beat** is excess return ≈ 0 (equal weight) and +0.029 (top-3 momentum), with a seed std of about 0.04 at 10 seeds. Detecting a gain of about 0.02 needs paired seeds: `compare_configs`, 10 seeds.
- **Turnover is the first problem** once costs return. A turnover penalty or costs during training may matter more than features.
- **No candidate feature passed** the supervised screen (`docs/research/feature_screen.md`), so feature ablations start from weak signals.

## Tables

### Last epoch per seed

|   seed |   eval/excess_log_return_ann |   eval/excess_log_return_ann_iqm |   eval/sharpe_ratio |   eval/max_drawdown |   eval/turnover |
|-------:|-----------------------------:|---------------------------------:|--------------------:|--------------------:|----------------:|
|      0 |                      -0.0357 |                          -0.0324 |              0.7453 |             -0.2795 |         98.1158 |
|      1 |                      -0.0419 |                          -0.0456 |              0.7988 |             -0.2132 |         30.493  |
|      2 |                      -0.0092 |                          -0.0092 |              0.7823 |             -0.3311 |         97.1014 |
|      3 |                      -0.0179 |                          -0.0243 |              0.8476 |             -0.2856 |         95.6239 |
|      4 |                       0.0641 |                           0.0604 |              1.119  |             -0.3463 |         68.7231 |
|      5 |                       0.0169 |                           0.0174 |              1.1578 |             -0.2321 |        109.944  |
|      6 |                       0.0342 |                           0.0364 |              1.0787 |             -0.229  |         82.0377 |
|      7 |                       0.0524 |                           0.0511 |              1.2723 |             -0.2557 |        113.175  |
|      8 |                      -0.0113 |                          -0.0116 |              0.7433 |             -0.3522 |        102.108  |
|      9 |                      -0.0352 |                          -0.0413 |              0.6626 |             -0.2806 |         90.6884 |

### Across seeds (last epoch)

|                                |    mean |     std |     IQM |     min |      max |
|:-------------------------------|--------:|--------:|--------:|--------:|---------:|
| eval/excess_log_return_ann     |  0.0016 |  0.0381 | -0.0037 | -0.0419 |   0.0641 |
| eval/excess_log_return_ann_iqm |  0.0001 |  0.0388 | -0.004  | -0.0456 |   0.0604 |
| eval/sharpe_ratio              |  0.9208 |  0.2141 |  0.8953 |  0.6626 |   1.2723 |
| eval/max_drawdown              | -0.2805 |  0.0497 | -0.2774 | -0.3522 |  -0.2132 |
| eval/turnover                  | 88.8009 | 24.2043 | 94.2791 | 30.493  | 113.175  |

### eval/excess_log_return_ann per epoch over seeds

|   epoch |    mean |    std |     IQM |
|--------:|--------:|-------:|--------:|
|       0 | -0.0248 | 0.0484 | -0.0214 |
|       1 | -0.0286 | 0.0426 | -0.0199 |
|       2 | -0.0279 | 0.0554 | -0.0296 |
|       3 | -0.0226 | 0.0416 | -0.0239 |
|       4 | -0.0141 | 0.0463 | -0.0175 |
|       5 | -0.0191 | 0.0458 | -0.0169 |
|       6 | -0.0187 | 0.0395 | -0.018  |
|       7 | -0.0367 | 0.0422 | -0.0339 |
|       8 | -0.0343 | 0.0285 | -0.0348 |
|       9 | -0.035  | 0.0165 | -0.0345 |
|      10 | -0.0264 | 0.0262 | -0.0218 |
|      11 | -0.0207 | 0.0258 | -0.0138 |
|      12 | -0.0218 | 0.0315 | -0.0187 |
|      13 | -0.0221 | 0.0221 | -0.0211 |
|      14 | -0.0093 | 0.0226 | -0.011  |
|      15 |  0.0081 | 0.0421 |  0.01   |
|      16 |  0.0118 | 0.0526 |  0.0074 |
|      17 |  0.005  | 0.0609 |  0.0005 |
|      18 |  0.0045 | 0.0545 |  0.0007 |
|      19 |  0.0188 | 0.0383 |  0.0154 |
|      20 |  0.0059 | 0.0336 |  0.0034 |
|      21 |  0.0114 | 0.0502 |  0.0129 |
|      22 |  0.0159 | 0.0424 |  0.0121 |
|      23 |  0.0132 | 0.0517 |  0.0154 |
|      24 |  0.0016 | 0.0381 | -0.0037 |

Best epoch per seed (selected on validation, optimistic): mean 0.0534, IQM 0.0499
Share of seed-epochs above 0: 36.80%

### Baselines on the same validation split

|                       |   excess_log_return_ann |   sharpe_ratio |   max_drawdown |   turnover |
|:----------------------|------------------------:|---------------:|---------------:|-----------:|
| buy_and_hold          |                 -0.0021 |         0.8571 |        -0.3373 |     0      |
| cash                  |                 -0.1102 |         0      |        -0      |     0.3077 |
| equal_weight_daily    |                  0      |         0.8492 |        -0.3469 |     1.5633 |
| equal_weight_monthly  |                 -0.0019 |         0.8437 |        -0.3441 |     0.3308 |
| inverse_vol_monthly   |                 -0.0146 |         0.8989 |        -0.2998 |     1.1066 |
| momentum_top3_monthly |                  0.0287 |         1.013  |        -0.3143 |     5.9224 |
| trend_monthly         |                 -0.0847 |         0.3112 |        -0.2926 |     1.8916 |

