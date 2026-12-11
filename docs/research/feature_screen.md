# Supervised feature screen

Generated on 2026-12-11 by `uv run python -m evaluation.feature_screen` (`src/evaluation/feature_screen.py`). Do not edit by hand.

Train pool of `etfs_eur` (45 ETFs), train split 2010-01-01 to 2018-06-30, 2159 dates. Stale rows (volume 0 or high equal to low) are excluded.
Target: forward log return from close t to close t+h, minus its equal-weight mean across the pool on date t. Method: [features.md](features.md), section 3a.

## Verdict

Pass rule: |t| > 3 at two or more horizons, each with the same IC sign in both halves of the train split.

| feature               |   IC h=1 |   IC h=5 |   IC h=21 |   t h=1 |   t h=5 |   t h=21 | same sign in halves (h=1/5/21)   | pass   |
|:----------------------|---------:|---------:|----------:|--------:|--------:|---------:|:---------------------------------|:-------|
| log_return_1          |   -0.002 |   -0.010 |    -0.002 |  -0.295 |   1.168 |    0.250 | yes/yes/yes                      | fail   |
| log_return_2          |   -0.009 |   -0.014 |    -0.001 |  -1.415 |   0.340 |   -0.042 | yes/yes/no                       | fail   |
| log_return_3          |   -0.006 |   -0.016 |    -0.001 |  -0.952 |  -0.920 |    0.081 | yes/yes/no                       | fail   |
| log_return_4          |   -0.014 |   -0.016 |    -0.003 |  -2.029 |  -1.761 |    1.135 | yes/yes/no                       | fail   |
| log_return_5          |   -0.012 |   -0.015 |    -0.004 |  -1.811 |  -1.410 |    0.143 | yes/yes/no                       | fail   |
| log_return_6          |   -0.008 |   -0.009 |    -0.002 |  -1.237 |  -0.448 |    0.157 | yes/yes/no                       | fail   |
| log_return_7          |   -0.006 |   -0.006 |    -0.002 |  -0.873 |  -0.590 |   -0.190 | yes/no/no                        | fail   |
| log_return_8          |   -0.005 |   -0.004 |     0.001 |  -0.736 |  -0.123 |   -0.641 | yes/no/no                        | fail   |
| log_return_9          |   -0.005 |   -0.002 |     0.002 |  -0.735 |   0.469 |   -0.662 | yes/no/no                        | fail   |
| scaled_return_0_1     |    0.002 |   -0.003 |    -0.000 |   0.277 |   1.599 |    0.172 | yes/no/no                        | fail   |
| scaled_return_1_5     |   -0.005 |   -0.000 |     0.001 |  -0.772 |  -0.897 |    0.302 | yes/no/no                        | fail   |
| scaled_return_5_21    |    0.004 |    0.002 |    -0.008 |   0.693 |  -0.205 |   -0.093 | no/no/no                         | fail   |
| scaled_return_21_63   |    0.008 |    0.011 |     0.024 |   1.276 |   1.022 |   -0.310 | yes/yes/no                       | fail   |
| scaled_return_63_126  |    0.012 |    0.017 |     0.028 |   1.912 |   1.127 |    1.083 | yes/yes/yes                      | fail   |
| scaled_return_126_252 |    0.012 |    0.009 |     0.006 |   1.949 |   0.535 |   -0.043 | yes/no/no                        | fail   |
| mom_12_1              |    0.015 |    0.016 |     0.022 |   2.349 |   1.034 |    0.225 | yes/yes/no                       | fail   |
| log_volatility_21     |    0.004 |    0.013 |     0.012 |   0.444 |   0.720 |    0.715 | no/yes/no                        | fail   |
| log_volatility_63     |    0.005 |    0.018 |     0.015 |   0.626 |   0.903 |    0.681 | no/yes/yes                       | fail   |
| vol_term_21_252       |   -0.000 |   -0.004 |    -0.012 |  -0.070 |  -0.340 |   -0.057 | no/no/yes                        | fail   |
| drawdown_252          |    0.013 |    0.023 |     0.037 |   2.175 |   1.453 |    1.000 | yes/yes/yes                      | fail   |
| stale_share_21        |    0.006 |    0.018 |     0.039 |   1.597 |   2.081 |    1.880 | no/yes/yes                       | fail   |
| garman_klass_ratio    |   -0.012 |   -0.029 |    -0.052 |  -2.878 |  -2.587 |   -2.998 | yes/yes/yes                      | fail   |
| beta_ew_63            |    0.013 |    0.030 |     0.041 |   1.440 |   1.503 |    1.240 | yes/yes/yes                      | fail   |
| corr_ew_63            |    0.021 |    0.043 |     0.072 |   2.772 |   2.644 |    2.014 | yes/yes/yes                      | fail   |

## Rank IC, h=1

Daily cross-sectional Spearman IC. ICIR is per date (not annualised). t uses one date in 1.

| feature               |      IC |   IC std |    ICIR |       t |   IC 1st half |   IC 2nd half |
|:----------------------|--------:|---------:|--------:|--------:|--------------:|--------------:|
| log_return_1          | -0.0019 |   0.3023 | -0.0064 | -0.2949 |       -0.0038 |       -0.0000 |
| log_return_2          | -0.0094 |   0.3074 | -0.0305 | -1.4153 |       -0.0121 |       -0.0067 |
| log_return_3          | -0.0063 |   0.3065 | -0.0205 | -0.9520 |       -0.0104 |       -0.0022 |
| log_return_4          | -0.0137 |   0.3141 | -0.0438 | -2.0292 |       -0.0167 |       -0.0108 |
| log_return_5          | -0.0122 |   0.3128 | -0.0391 | -1.8114 |       -0.0085 |       -0.0159 |
| log_return_6          | -0.0084 |   0.3155 | -0.0267 | -1.2370 |       -0.0072 |       -0.0096 |
| log_return_7          | -0.0059 |   0.3140 | -0.0188 | -0.8730 |       -0.0045 |       -0.0074 |
| log_return_8          | -0.0049 |   0.3100 | -0.0159 | -0.7358 |       -0.0077 |       -0.0021 |
| log_return_9          | -0.0049 |   0.3096 | -0.0158 | -0.7347 |       -0.0053 |       -0.0045 |
| scaled_return_0_1     |  0.0016 |   0.2750 |  0.0060 |  0.2769 |        0.0009 |        0.0024 |
| scaled_return_1_5     | -0.0047 |   0.2839 | -0.0166 | -0.7718 |       -0.0014 |       -0.0081 |
| scaled_return_5_21    |  0.0042 |   0.2781 |  0.0149 |  0.6926 |       -0.0044 |        0.0128 |
| scaled_return_21_63   |  0.0077 |   0.2784 |  0.0275 |  1.2761 |        0.0137 |        0.0016 |
| scaled_return_63_126  |  0.0115 |   0.2799 |  0.0413 |  1.9125 |        0.0124 |        0.0107 |
| scaled_return_126_252 |  0.0117 |   0.2795 |  0.0420 |  1.9488 |        0.0209 |        0.0025 |
| mom_12_1              |  0.0146 |   0.2879 |  0.0507 |  2.3493 |        0.0222 |        0.0069 |
| log_volatility_21     |  0.0037 |   0.3881 |  0.0096 |  0.4437 |       -0.0015 |        0.0090 |
| log_volatility_63     |  0.0053 |   0.3942 |  0.0135 |  0.6258 |       -0.0003 |        0.0110 |
| vol_term_21_252       | -0.0004 |   0.2514 | -0.0015 | -0.0705 |        0.0013 |       -0.0021 |
| drawdown_252          |  0.0128 |   0.2733 |  0.0469 |  2.1751 |        0.0123 |        0.0134 |
| stale_share_21        |  0.0062 |   0.1794 |  0.0344 |  1.5968 |        0.0133 |       -0.0010 |
| garman_klass_ratio    | -0.0122 |   0.1958 | -0.0621 | -2.8780 |       -0.0150 |       -0.0093 |
| beta_ew_63            |  0.0131 |   0.4231 |  0.0311 |  1.4400 |        0.0083 |        0.0180 |
| corr_ew_63            |  0.0214 |   0.3573 |  0.0598 |  2.7721 |        0.0207 |        0.0221 |

## Rank IC, h=5

Daily cross-sectional Spearman IC. ICIR is per date (not annualised). t uses one date in 5.

| feature               |      IC |   IC std |    ICIR |       t |   IC 1st half |   IC 2nd half |
|:----------------------|--------:|---------:|--------:|--------:|--------------:|--------------:|
| log_return_1          | -0.0096 |   0.3074 | -0.0311 |  1.1677 |       -0.0026 |       -0.0166 |
| log_return_2          | -0.0144 |   0.3125 | -0.0460 |  0.3398 |       -0.0083 |       -0.0206 |
| log_return_3          | -0.0160 |   0.3170 | -0.0505 | -0.9197 |       -0.0096 |       -0.0224 |
| log_return_4          | -0.0162 |   0.3197 | -0.0506 | -1.7614 |       -0.0119 |       -0.0205 |
| log_return_5          | -0.0146 |   0.3210 | -0.0456 | -1.4099 |       -0.0087 |       -0.0206 |
| log_return_6          | -0.0088 |   0.3183 | -0.0276 | -0.4481 |       -0.0039 |       -0.0137 |
| log_return_7          | -0.0064 |   0.3174 | -0.0202 | -0.5900 |        0.0013 |       -0.0142 |
| log_return_8          | -0.0037 |   0.3151 | -0.0117 | -0.1229 |        0.0055 |       -0.0129 |
| log_return_9          | -0.0017 |   0.3138 | -0.0056 |  0.4689 |        0.0106 |       -0.0142 |
| scaled_return_0_1     | -0.0030 |   0.2788 | -0.0106 |  1.5992 |        0.0034 |       -0.0093 |
| scaled_return_1_5     | -0.0003 |   0.2882 | -0.0012 | -0.8970 |        0.0014 |       -0.0021 |
| scaled_return_5_21    |  0.0019 |   0.2858 |  0.0066 | -0.2047 |       -0.0067 |        0.0105 |
| scaled_return_21_63   |  0.0109 |   0.2895 |  0.0377 |  1.0218 |        0.0172 |        0.0046 |
| scaled_return_63_126  |  0.0171 |   0.2914 |  0.0585 |  1.1270 |        0.0159 |        0.0182 |
| scaled_return_126_252 |  0.0095 |   0.2923 |  0.0323 |  0.5355 |        0.0285 |       -0.0098 |
| mom_12_1              |  0.0163 |   0.3089 |  0.0526 |  1.0338 |        0.0306 |        0.0018 |
| log_volatility_21     |  0.0134 |   0.4015 |  0.0333 |  0.7199 |        0.0064 |        0.0204 |
| log_volatility_63     |  0.0178 |   0.4094 |  0.0434 |  0.9029 |        0.0100 |        0.0256 |
| vol_term_21_252       | -0.0042 |   0.2498 | -0.0167 | -0.3397 |        0.0046 |       -0.0130 |
| drawdown_252          |  0.0229 |   0.2871 |  0.0797 |  1.4533 |        0.0246 |        0.0211 |
| stale_share_21        |  0.0185 |   0.1737 |  0.1065 |  2.0810 |        0.0297 |        0.0072 |
| garman_klass_ratio    | -0.0288 |   0.1950 | -0.1477 | -2.5867 |       -0.0351 |       -0.0225 |
| beta_ew_63            |  0.0297 |   0.4282 |  0.0693 |  1.5032 |        0.0248 |        0.0346 |
| corr_ew_63            |  0.0432 |   0.3501 |  0.1234 |  2.6445 |        0.0466 |        0.0398 |

## Rank IC, h=21

Daily cross-sectional Spearman IC. ICIR is per date (not annualised). t uses one date in 21.

| feature               |      IC |   IC std |    ICIR |       t |   IC 1st half |   IC 2nd half |
|:----------------------|--------:|---------:|--------:|--------:|--------------:|--------------:|
| log_return_1          | -0.0017 |   0.2966 | -0.0058 |  0.2498 |       -0.0028 |       -0.0006 |
| log_return_2          | -0.0012 |   0.3047 | -0.0039 | -0.0415 |       -0.0043 |        0.0020 |
| log_return_3          | -0.0005 |   0.3075 | -0.0017 |  0.0805 |       -0.0054 |        0.0045 |
| log_return_4          | -0.0033 |   0.3106 | -0.0106 |  1.1351 |       -0.0091 |        0.0027 |
| log_return_5          | -0.0043 |   0.3128 | -0.0137 |  0.1432 |       -0.0093 |        0.0008 |
| log_return_6          | -0.0022 |   0.3115 | -0.0071 |  0.1569 |       -0.0097 |        0.0055 |
| log_return_7          | -0.0017 |   0.3087 | -0.0056 | -0.1902 |       -0.0103 |        0.0070 |
| log_return_8          |  0.0011 |   0.3074 |  0.0035 | -0.6415 |       -0.0098 |        0.0122 |
| log_return_9          |  0.0019 |   0.3049 |  0.0064 | -0.6619 |       -0.0100 |        0.0142 |
| scaled_return_0_1     | -0.0002 |   0.2716 | -0.0008 |  0.1724 |       -0.0024 |        0.0020 |
| scaled_return_1_5     |  0.0006 |   0.2821 |  0.0020 |  0.3018 |       -0.0050 |        0.0063 |
| scaled_return_5_21    | -0.0085 |   0.2716 | -0.0312 | -0.0933 |       -0.0360 |        0.0197 |
| scaled_return_21_63   |  0.0236 |   0.2862 |  0.0823 | -0.3102 |        0.0539 |       -0.0075 |
| scaled_return_63_126  |  0.0276 |   0.2917 |  0.0947 |  1.0830 |        0.0080 |        0.0477 |
| scaled_return_126_252 |  0.0058 |   0.2978 |  0.0196 | -0.0426 |        0.0531 |       -0.0425 |
| mom_12_1              |  0.0221 |   0.3121 |  0.0709 |  0.2248 |        0.0520 |       -0.0084 |
| log_volatility_21     |  0.0123 |   0.3823 |  0.0321 |  0.7150 |       -0.0003 |        0.0252 |
| log_volatility_63     |  0.0147 |   0.3982 |  0.0368 |  0.6805 |        0.0016 |        0.0281 |
| vol_term_21_252       | -0.0122 |   0.2560 | -0.0475 | -0.0569 |       -0.0026 |       -0.0219 |
| drawdown_252          |  0.0372 |   0.2836 |  0.1314 |  1.0001 |        0.0414 |        0.0330 |
| stale_share_21        |  0.0385 |   0.1735 |  0.2220 |  1.8798 |        0.0506 |        0.0262 |
| garman_klass_ratio    | -0.0517 |   0.1934 | -0.2670 | -2.9978 |       -0.0576 |       -0.0456 |
| beta_ew_63            |  0.0409 |   0.4024 |  0.1017 |  1.2404 |        0.0342 |        0.0478 |
| corr_ew_63            |  0.0721 |   0.3192 |  0.2258 |  2.0138 |        0.0779 |        0.0660 |

## Purged walk-forward ridge

Each feature is z-scored across the pool on each date and clipped to ±5. The dates are cut into 6 blocks; each of the last 5 is a test fold whose model trains on all earlier dates, minus a purge of h dates (targets that reach the fold) and an embargo of h more. Closed-form ridge, penalty 0.1 per training row, no intercept (the target is demeaned per date). Rows need every feature, so an ETF joins once its 252-day features exist. Scores are the mean daily rank IC of the out-of-sample predictions.

- h=1: all features, out-of-sample IC 0.0051, t 0.80, halves -0.0083 / 0.0185.
- h=5: all features, out-of-sample IC 0.0162, t -0.10, halves -0.0014 / 0.0337.
- h=21: all features, out-of-sample IC 0.0520, t 1.75, halves 0.0684 / 0.0355.

### Single-feature importance

Out-of-sample IC of a ridge on that feature alone: its rank IC, with the sign learned on past folds. Immune to substitution between correlated features.

|                       |   SFI IC h=1 |   SFI IC h=5 |   SFI IC h=21 |
|:----------------------|-------------:|-------------:|--------------:|
| log_return_1          |      -0.0022 |       0.0115 |        0.0013 |
| log_return_2          |      -0.0015 |       0.0144 |        0.0000 |
| log_return_3          |       0.0044 |       0.0172 |        0.0100 |
| log_return_4          |       0.0130 |       0.0162 |        0.0037 |
| log_return_5          |      -0.0009 |       0.0156 |        0.0061 |
| log_return_6          |       0.0091 |       0.0096 |        0.0047 |
| log_return_7          |       0.0047 |       0.0073 |        0.0035 |
| log_return_8          |       0.0040 |       0.0052 |        0.0010 |
| log_return_9          |       0.0047 |       0.0043 |       -0.0001 |
| scaled_return_0_1     |       0.0015 |      -0.0101 |        0.0004 |
| scaled_return_1_5     |       0.0053 |      -0.0010 |        0.0009 |
| scaled_return_5_21    |      -0.0047 |      -0.0009 |       -0.0024 |
| scaled_return_21_63   |       0.0035 |       0.0115 |        0.0261 |
| scaled_return_63_126  |       0.0108 |       0.0206 |        0.0367 |
| scaled_return_126_252 |      -0.0148 |      -0.0009 |       -0.0052 |
| mom_12_1              |       0.0083 |       0.0100 |        0.0025 |
| log_volatility_21     |       0.0085 |      -0.0166 |       -0.0265 |
| log_volatility_63     |       0.0050 |      -0.0106 |       -0.0314 |
| vol_term_21_252       |      -0.0036 |      -0.0032 |       -0.0236 |
| drawdown_252          |       0.0156 |       0.0305 |        0.0397 |
| stale_share_21        |       0.0023 |       0.0175 |        0.0170 |
| garman_klass_ratio    |       0.0098 |       0.0228 |        0.0466 |
| beta_ew_63            |       0.0122 |      -0.0165 |       -0.0443 |
| corr_ew_63            |       0.0075 |       0.0471 |        0.0792 |

### Clustered permutation importance

Features linked by a chain of pooled |Spearman| > 0.7 form a cluster (single linkage, on the ridge inputs). A cluster's features are shuffled together across ETFs within each date, on the test folds of the full model; the table shows the drop in out-of-sample IC, averaged over 3 shuffles. Positive means the model uses the cluster.

| cluster                                                                                                                           |   IC drop h=1 |   IC drop h=5 |   IC drop h=21 |
|:----------------------------------------------------------------------------------------------------------------------------------|--------------:|--------------:|---------------:|
| log_return_1, scaled_return_0_1                                                                                                   |       -0.0049 |       -0.0001 |         0.0006 |
| log_return_2, log_return_3, log_return_4, log_return_5, log_return_6, log_return_7, log_return_8, log_return_9, scaled_return_1_5 |        0.0032 |        0.0127 |         0.0028 |
| scaled_return_5_21                                                                                                                |       -0.0007 |        0.0005 |         0.0025 |
| scaled_return_21_63                                                                                                               |        0.0011 |       -0.0053 |         0.0052 |
| scaled_return_63_126                                                                                                              |       -0.0012 |       -0.0024 |         0.0003 |
| scaled_return_126_252, mom_12_1                                                                                                   |       -0.0006 |       -0.0069 |        -0.0049 |
| vol_term_21_252                                                                                                                   |       -0.0002 |        0.0001 |         0.0016 |
| drawdown_252                                                                                                                      |        0.0008 |        0.0051 |         0.0234 |
| stale_share_21                                                                                                                    |       -0.0017 |       -0.0024 |        -0.0055 |
| garman_klass_ratio                                                                                                                |        0.0036 |        0.0139 |         0.0366 |
| log_volatility_21, log_volatility_63, beta_ew_63                                                                                  |       -0.0008 |       -0.0114 |         0.0010 |
| corr_ew_63                                                                                                                        |        0.0017 |        0.0146 |         0.0497 |

## Caveats

- Multiple testing: 24 features x 3 horizons = 72 tests, so a few |t| near 2 are expected by chance. |t| > 3 and the sign check guard against this, not fully.
- Effective breadth is smaller than the pool: correlated ETFs (same index, same asset class) move together, so the daily IC rests on fewer independent bets than ETFs and the t-stats are optimistic.
- For h > 1 the t-stat uses one date in h (about 430 dates at h=5, 100 at h=21), so its sign can differ from the mean IC over all dates; the t is the noisier number.
- Cross-sectional z-scores (features.md #4) and beta or correlation to the equal weight (#5, #6) need the episode's ETFs. Here the z-score is taken across the whole pool (it leaves the rank IC unchanged, so it is the ridge input instead of a row) and beta_ew_63 and corr_ew_63 use the pool-wide equal weight. Both approximate what an episode of a few ETFs would give.
- log_volatility_n has the rank IC of volatility_n; only the ridge sees the difference.
- Market-level features (#10 market context, #11 turn-of-month) are the same for every ETF on a date, so they have no cross-sectional IC and are not screened.
- mom_12_1 is the registry's scaled_return_21_252 (vol-scaled 12-1 momentum).
- The ridge penalty and fold count are fixed, not tuned. The ridge halves are the halves of its out-of-sample dates, not of the train split.
- The pool grows over the split as ETFs list, so early dates have fewer ETFs (dates with fewer than 10 are dropped from the IC).
