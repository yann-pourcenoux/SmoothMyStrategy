# Phase 2: feature ablations (December 2026)

Do the strongest candidates of the supervised feature screen help the RL agent (issue #42)?

## Setup

- **Owner decision:** no candidate passed the screen (`docs/research/feature_screen.md`), so test the strongest screened features anyway, with add-one-in RL ablations.
- **Arms,** each adding to the base features `log_return_1..9`:

| arm | features added | issue |
|---|---|---|
| a | none (the base `train_multi_etf`) | |
| drawdown | `drawdown_252` | #65 |
| garman_klass | `garman_klass_ratio` | (screen candidate) |
| beta_corr_ew | `beta_ew_63`, `corr_ew_63` | #64 |

  `beta_ew_63` and `corr_ew_63` use the equal-weight portfolio of the loaded pool, as the screen did, not the episode's equal weight (see #64).
- **Commit** `0c2b0c1`, with `batch_size=1` and training at 0 bps, the defaults after #98 and #113.
- **Seeds:** 0 to 9 per arm, paired, one torch thread each, at most 8 runs at a time. The base arm is bit-identical to arm a of `docs/research/batch_episodes/` (seeds 0–6 rerun and checked), so seeds 7–9 reuse those runs.
- **Evaluation:** validation pool over the validation split, 16 fixed subsets, at 0 bps.
- **Net excess** = excess − turnover × 0.001, the excess return after 10 bps per unit traded.
- **Phase 2 rule:** adopt a group only if the paired 95% CI of the excess-return difference at 10 bps (net) is above 0, over at least 5 paired seeds, or 10 if borderline.
- **To reproduce:** train each arm with `training.preprocessing.technical_indicators=[log_return_1,...,log_return_9,<features>]`. Then run `uv run python docs/research/phase2/ablation_analyse.py <root>`, where `<root>/a` holds the base arm and `<root>/<arm>` each ablation.

## Result

- **Overall:** cross-sectional momentum z-scores (#63) pass and become the default features, added to `log_return_1..9`. See the follow-up below.
- **First round: no group passes the rule.** None of these three features is adopted.

| B − A over 10 paired seeds | gross excess | net excess (10 bps) | turnover |
|---|---|---|---|
| drawdown | +0.016 [−0.010, +0.043] | +0.027 [−0.003, +0.057] | −10 [−25, +6] |
| beta_corr_ew | −0.003 [−0.029, +0.026] | +0.025 [−0.003, +0.058] | −28 [−37, −19] |
| garman_klass | −0.007 [−0.031, +0.021] | +0.007 [−0.011, +0.027] | −14 [−29, −0.2] |

- **`drawdown_252` is the only one with a positive gross point estimate.** Its mean excess is +0.0003 against −0.016, the first arm in this project to average at equal weight with the current setup. It is within noise, and its CI includes 0 for both gross and net.
- **`beta_ew_63`/`corr_ew_63` cut turnover by a third** without changing the gross return. Its net gain comes from trading less, not from better picks.
- **`garman_klass_ratio` does nothing useful.**
- **Every arm still trades 50 to 66 times a year.** No feature set fixes the churn. Eight episodes per epoch (#113) cut it more.

## Reading

The screen predicted weak signals, and the RL ablations agree: no feature moves the excess return clearly above equal weight. Drawdown is the closest call. A larger test (20 seeds) could settle it, but even its point estimate (+0.016) is below top-3 momentum (+0.029).

Still untested at that point: volatility-scaled return segments (#61), volatility level and term structure (#62), cross-sectional momentum z-scores (#63) and the episode-level beta and correlation (#64). The owner chose to test only the top screened features.

## Follow-up: segments and cross-sectional momentum

The owner then asked for #61 and #63 too.

- **Arms,** against the same base arm a, 10 paired seeds each:
  - **segments (#61):** `scaled_return_0_1`, `_1_5`, `_5_21`, `_21_63`, `_63_126` and `_126_252`, instead of `log_return_1..9`. Commit `0c2b0c1`.
  - **xs_momentum (#63):** `log_return_1..9` plus `xs_scaled_return_21_63`, `_63_126` and `_126_252`. These are the momentum segments z-scored across the episode's ETFs at every step (#121). Commit `d5a9cf1`.
  - **segments_xs:** the six segments plus the three z-scores. Commit `d5a9cf1`.
- **Base check:** the base arm is bit-identical at `d5a9cf1` (seed 0 rerun).

| B − A over 10 paired seeds | gross excess | net excess (10 bps) | turnover |
|---|---|---|---|
| xs_momentum | +0.024 [−0.003, +0.053] | **+0.053 [+0.022, +0.082]** | −29 [−42, −17] |
| segments | −0.006 [−0.021, +0.014] | **+0.035 [+0.016, +0.054]** | −41 [−55, −26] |
| segments_xs | +0.018 [−0.004, +0.039] | **+0.067 [+0.035, +0.095]** | −49 [−64, −34] |

- **All three pass the Phase 2 rule** (net CI above 0).
- **xs_momentum** has the highest gross excess: +0.008 on average, the first arm in this project above equal weight. Its gross CI still includes 0.
- **segments** wins through turnover alone: gross is unchanged and Sharpe drops (0.61 against 0.76).
- **segments_xs against xs_momentum:** net +0.014, CI [−0.013, +0.043]; gross −0.006, CI [−0.031, +0.021]; turnover −20, CI [−29, −11]. The combination trades less but does not earn more.
- **Owner's rule:** adopt the combination only if it beats xs_momentum on net excess, else xs_momentum. It does not, so **xs_momentum becomes the default** of `train_multi_etf` and the base for Phase 3.
- **Caveat:** six groups were tested on the same validation split, so one of them could pass by chance. xs_momentum's net CI low (+0.022) is well clear of 0. Its gross gain is not established.

To reproduce: run `ablation_analyse.py` on a root whose `a`, `segments`, `xs_momentum` and `segments_xs` hold the arms.

### Follow-up tables

The tables below are the output of `ablation_analyse.py`.

#### Last epoch, mean over seeds

| arm         |   eval/excess_log_return_ann |   net_excess |   eval/turnover |   eval/sharpe_ratio |   eval/max_drawdown |
|:------------|-----------------------------:|-------------:|----------------:|--------------------:|--------------------:|
| a           |                      -0.0161 |      -0.0921 |         76.0006 |              0.7599 |             -0.2286 |
| segments    |                      -0.0219 |      -0.0572 |         35.2532 |              0.614  |             -0.261  |
| segments_xs |                       0.0021 |      -0.025  |         27.0969 |              0.7535 |             -0.2636 |
| xs_momentum |                       0.0078 |      -0.0393 |         47.1099 |              0.834  |             -0.2551 |

#### segments - a, paired over seeds (last epoch)

|                            |   mean a |   mean segments |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|----------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |         -0.0219 |     -0.0059 |  -0.0213 |    0.0135 |         0.3 |
| net_excess                 |  -0.0921 |         -0.0572 |      0.0349 |   0.0159 |    0.0543 |         0.8 |
| eval/turnover              |  76.0006 |         35.2532 |    -40.7475 | -54.9898 |  -26.1623 |         0   |
| eval/sharpe_ratio          |   0.7599 |          0.614  |     -0.1459 |  -0.2962 |    0.0095 |         0.2 |
| eval/max_drawdown          |  -0.2286 |         -0.261  |     -0.0325 |  -0.081  |    0.0109 |         0.5 |

Phase 2 rule (net excess CI above 0): PASS; gross excess CI [-0.0213, 0.0135]

#### segments_xs - a, paired over seeds (last epoch)

|                            |   mean a |   mean segments_xs |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|-------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |             0.0021 |      0.0182 |  -0.0041 |    0.0391 |         0.5 |
| net_excess                 |  -0.0921 |            -0.025  |      0.0671 |   0.0354 |    0.0949 |         0.8 |
| eval/turnover              |  76.0006 |            27.0969 |    -48.9038 | -63.591  |  -33.9976 |         0   |
| eval/sharpe_ratio          |   0.7599 |             0.7535 |     -0.0064 |  -0.1611 |    0.1387 |         0.5 |
| eval/max_drawdown          |  -0.2286 |            -0.2636 |     -0.035  |  -0.0816 |    0.0082 |         0.4 |

Phase 2 rule (net excess CI above 0): PASS; gross excess CI [-0.0041, 0.0391]

#### xs_momentum - a, paired over seeds (last epoch)

|                            |   mean a |   mean xs_momentum |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|-------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |             0.0078 |      0.0238 |  -0.003  |    0.0532 |         0.7 |
| net_excess                 |  -0.0921 |            -0.0393 |      0.0527 |   0.0218 |    0.0822 |         0.8 |
| eval/turnover              |  76.0006 |            47.1099 |    -28.8907 | -41.9194 |  -16.611  |         0   |
| eval/sharpe_ratio          |   0.7599 |             0.834  |      0.0741 |  -0.0698 |    0.2575 |         0.3 |
| eval/max_drawdown          |  -0.2286 |            -0.2551 |     -0.0266 |  -0.0553 |    0.0003 |         0.4 |

Phase 2 rule (net excess CI above 0): PASS; gross excess CI [-0.0030, 0.0532]

#### Mean excess return per epoch over seeds

|   epoch |       a |   segments |   segments_xs |   xs_momentum |
|--------:|--------:|-----------:|--------------:|--------------:|
|       0 | -0.0274 |    -0.0075 |       -0.0115 |       -0.0276 |
|       1 | -0.0128 |    -0.0109 |       -0.0077 |       -0.0043 |
|       2 | -0.0317 |    -0.0302 |       -0.0215 |        0.001  |
|       3 | -0.0146 |    -0.0259 |       -0.0204 |        0.0042 |
|       4 | -0.0213 |     0.005  |       -0.0074 |       -0.0068 |
|       5 | -0.0184 |    -0.0063 |        0.0079 |        0.0108 |
|       6 | -0.0173 |    -0.0016 |        0.0051 |        0.0054 |
|       7 | -0.0044 |    -0.0057 |       -0.0077 |        0.0116 |
|       8 | -0.0095 |    -0.0058 |       -0.0013 |        0.0227 |
|       9 | -0.0025 |    -0.0121 |       -0.0092 |        0.0135 |
|      10 |  0.0032 |    -0.0029 |       -0.007  |        0.013  |
|      11 |  0.0025 |    -0.0002 |       -0.0042 |        0.0104 |
|      12 |  0.0006 |    -0.0124 |       -0.0113 |        0.0154 |
|      13 |  0.0012 |    -0.0237 |       -0.0258 |        0.008  |
|      14 | -0.0223 |    -0.017  |       -0.0326 |        0.0083 |
|      15 | -0.0078 |    -0.0036 |       -0.0135 |        0.0073 |
|      16 | -0.0103 |    -0.0195 |       -0.0191 |        0.0144 |
|      17 | -0.0088 |    -0.0135 |       -0.0137 |        0.0104 |
|      18 | -0.0144 |    -0.0143 |       -0.0095 |        0.0115 |
|      19 | -0.0081 |    -0.0137 |       -0.004  |        0.0074 |
|      20 | -0.0108 |    -0.0139 |       -0.0072 |        0.0101 |
|      21 | -0.0123 |    -0.0211 |       -0.0137 |        0.0049 |
|      22 | -0.0025 |    -0.0155 |       -0.0024 |        0.0086 |
|      23 | -0.0056 |    -0.0163 |        0.0048 |        0.0043 |
|      24 | -0.0161 |    -0.0219 |        0.0021 |        0.0078 |

## Tables

The tables below are the output of `ablation_analyse.py`.

### Last epoch, mean over seeds

| arm          |   eval/excess_log_return_ann |   net_excess |   eval/turnover |   eval/sharpe_ratio |   eval/max_drawdown |
|:-------------|-----------------------------:|-------------:|----------------:|--------------------:|--------------------:|
| a            |                      -0.0161 |      -0.0921 |         76.0006 |              0.7599 |             -0.2286 |
| beta_corr_ew |                      -0.0191 |      -0.0676 |         48.4266 |              0.7147 |             -0.2187 |
| drawdown     |                       0.0003 |      -0.0654 |         65.6161 |              0.8596 |             -0.248  |
| garman_klass |                      -0.0233 |      -0.0848 |         61.5787 |              0.6792 |             -0.215  |

### beta_corr_ew - a, paired over seeds (last epoch)

|                            |   mean a |   mean beta_corr_ew |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|--------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |             -0.0191 |     -0.0031 |  -0.0286 |    0.0262 |         0.3 |
| net_excess                 |  -0.0921 |             -0.0676 |      0.0245 |  -0.0032 |    0.0577 |         0.7 |
| eval/turnover              |  76.0006 |             48.4266 |    -27.5741 | -37.068  |  -19.143  |         0   |
| eval/sharpe_ratio          |   0.7599 |              0.7147 |     -0.0452 |  -0.2258 |    0.1656 |         0.3 |
| eval/max_drawdown          |  -0.2286 |             -0.2187 |      0.0099 |  -0.0288 |    0.0553 |         0.5 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0286, 0.0262]

### drawdown - a, paired over seeds (last epoch)

|                            |   mean a |   mean drawdown |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|----------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |          0.0003 |      0.0163 |  -0.01   |    0.0425 |         0.6 |
| net_excess                 |  -0.0921 |         -0.0654 |      0.0267 |  -0.0029 |    0.0573 |         0.6 |
| eval/turnover              |  76.0006 |         65.6161 |    -10.3845 | -25.1728 |    5.8501 |         0.3 |
| eval/sharpe_ratio          |   0.7599 |          0.8596 |      0.0997 |  -0.0976 |    0.2848 |         0.7 |
| eval/max_drawdown          |  -0.2286 |         -0.248  |     -0.0194 |  -0.0673 |    0.0233 |         0.4 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0100, 0.0425]

### garman_klass - a, paired over seeds (last epoch)

|                            |   mean a |   mean garman_klass |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|--------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |  -0.0161 |             -0.0233 |     -0.0072 |  -0.0313 |    0.0207 |         0.3 |
| net_excess                 |  -0.0921 |             -0.0848 |      0.0072 |  -0.0108 |    0.0268 |         0.6 |
| eval/turnover              |  76.0006 |             61.5787 |    -14.422  | -29.1251 |   -0.238  |         0.2 |
| eval/sharpe_ratio          |   0.7599 |              0.6792 |     -0.0807 |  -0.2189 |    0.1131 |         0.1 |
| eval/max_drawdown          |  -0.2286 |             -0.215  |      0.0136 |  -0.0196 |    0.0479 |         0.5 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0313, 0.0207]

### Mean excess return per epoch over seeds

|   epoch |       a |   beta_corr_ew |   drawdown |   garman_klass |
|--------:|--------:|---------------:|-----------:|---------------:|
|       0 | -0.0274 |        -0.0009 |    -0.0383 |        -0.0248 |
|       1 | -0.0128 |        -0.0035 |    -0.0314 |        -0.0012 |
|       2 | -0.0317 |        -0.017  |    -0.0386 |        -0.0346 |
|       3 | -0.0146 |         0.0061 |    -0.0499 |        -0.0427 |
|       4 | -0.0213 |         0.0029 |    -0.0228 |        -0.0271 |
|       5 | -0.0184 |        -0.004  |    -0.0204 |        -0.0304 |
|       6 | -0.0173 |        -0.0149 |     0.0035 |        -0.0261 |
|       7 | -0.0044 |        -0.0201 |    -0.0016 |        -0.0301 |
|       8 | -0.0095 |        -0.0123 |     0.0035 |        -0.0301 |
|       9 | -0.0025 |        -0.0179 |    -0.0084 |        -0.034  |
|      10 |  0.0032 |        -0.0147 |     0.0008 |        -0.0201 |
|      11 |  0.0025 |        -0.0089 |     0.0115 |        -0.0196 |
|      12 |  0.0006 |        -0.0101 |     0.0064 |        -0.0175 |
|      13 |  0.0012 |        -0.0051 |    -0.0049 |        -0.0093 |
|      14 | -0.0223 |        -0.0076 |    -0.002  |        -0.0098 |
|      15 | -0.0078 |        -0.0098 |     0.0079 |        -0.0107 |
|      16 | -0.0103 |        -0.0048 |     0.0059 |        -0.0232 |
|      17 | -0.0088 |        -0.0095 |     0.0028 |        -0.0176 |
|      18 | -0.0144 |        -0.013  |    -0.0025 |        -0.0273 |
|      19 | -0.0081 |        -0.0116 |     0.001  |        -0.0183 |
|      20 | -0.0108 |        -0.0162 |     0.0013 |        -0.0206 |
|      21 | -0.0123 |        -0.0185 |     0.0017 |        -0.0268 |
|      22 | -0.0025 |        -0.0133 |     0.0071 |        -0.0204 |
|      23 | -0.0056 |        -0.0269 |    -0.001  |        -0.0283 |
|      24 | -0.0161 |        -0.0191 |     0.0003 |        -0.0233 |
