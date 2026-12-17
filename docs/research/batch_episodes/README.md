# Several episodes per epoch (December 2026)

Does training on 8 episodes per epoch instead of 1 make learning more stable or better (issue #113)?

## Setup

- **Question:** each epoch of `train_multi_etf` collects one 504-day episode of 5 ETFs, then runs 1000 gradient updates. A run sees 25 episodes, about 12.6k transitions, and samples each one about 1000 times. With `training.environment.batch_size=8`, each epoch collects 8 episodes with 8 ETF draws, for the same 1000 updates, so the replay ratio drops 8×.
- **Arms:** a = `train_multi_etf`; b = the same with `training.environment.batch_size=8`. Commit `6ec90ca` for both, unchanged otherwise.
- **Seeds:** 0 to 9 per arm, paired, one torch thread each, at most 8 runs at a time.
- **Evaluation:** validation pool over the validation split, 16 fixed subsets, at 0 bps.
- **Price store:** downloaded on 2026-12-16. Arm a is not comparable with Phase 1's numbers: the data and the collector (#100) changed since.
- **To reproduce:**
  - Train each arm with `uv run python -c "from evaluation.compare import train; ..."`, or queue the runs with a launcher. Seed s of arm b adds `training.environment.batch_size=8`.
  - Produce the tables below with `uv run python docs/research/batch_episodes/batch_analyse.py <dir with a/ and b/>`.

## Result

- **Decision rule fails.** The rule was to adopt `batch_size=8` if the excess-return CI is above 0.
  - Arm b's excess return is lower: mean −0.035 against −0.016.
  - Paired difference −0.019, 95% CI [−0.050, +0.015], P(B > A) = 0.4.
  - This is within noise, but it points the wrong way.
- **Turnover drops by more than half,** from 76× to 29× a year. The paired difference is −47, CI [−61, −32], and every seed trades less.
- **Net of 10 bps costs, b looks better but not significantly.** Net excess (excess − turnover × 0.001) is −0.064 against −0.092. The difference is +0.028, CI [−0.012, +0.070], P(B > A) = 0.6.
- **Drawdown improves.** Max drawdown is −0.18 against −0.23, a difference of +0.044 with CI [+0.021, +0.068]. Sharpe is unchanged (0.72 against 0.76).
- **Stability does not improve.** The seed std of the excess return is 0.035 against 0.033. Arm b's learning curve sits below arm a's from epoch 5 on, and neither arm ends above 0.
- **Cost:** about the same time per epoch (41.6 s against 41.3 s). The batched env steps all 8 episodes at once.

## Reading

More data per update makes the policy trade much less and lowers drawdowns, but it does not earn more than equal weight. Neither arm beats equal weight gross of costs. Arm b's lower excess return could be underfitting, since each transition now gets about 125 updates instead of 1000; more updates per epoch would test that. Its lower turnover would matter once costs are on.

The rule fails, so the default stays at `batch_size=1`. The owner decides whether the turnover and drawdown gains justify switching anyway.

## Follow-up: more updates per epoch

The owner asked whether arm b's lower return was underfitting before deciding. Arm c tests it.

- **Arm c:** `training.environment.batch_size=8 training.parameters.num_steps_per_epoch=4000 training.optimizer.T_max=400000`. The same commit and seeds as arms a and b.
  - With 4000 updates per epoch, each transition gets about 500 updates.
  - `T_max` scales with the updates, so the cosine learning rate decays the same way as in arm a.
- **Excess return is worse, not better:** −0.043 against −0.016 for arm a. The difference is −0.027, 95% CI [−0.057, +0.003], P(C > A) = 0.4. Underfitting does not explain arm b's lower return.
- **Turnover is the lowest so far:** 24× a year against 76×, a difference of −52 with CI [−66, −37].
- **Net of 10 bps costs:** +0.026 against arm a, CI [−0.009, +0.061]. Against arm b: −0.003, CI [−0.037, +0.038].
- **Cost:** epochs take 117 s against 41 s.

**Owner decision (2026-12-17):** keep `batch_size=1` as the default and close #113. More episodes per epoch is the strongest lever on churn found so far, so revisit it once costs are turned on.

To reproduce arm c's tables: `uv run python docs/research/batch_episodes/batch_analyse.py <dir>`, with `<dir>/a` linking to arm a and `<dir>/b` linking to arm c.

## Tables

The tables below are the output of `batch_analyse.py`.

### Last epoch per seed

|   seed |   ('a (1 episode)', 'eval/excess_log_return_ann') |   ('a (1 episode)', 'eval/turnover') |   ('a (1 episode)', 'eval/sharpe_ratio') |   ('a (1 episode)', 'eval/max_drawdown') |   ('b (8 episodes)', 'eval/excess_log_return_ann') |   ('b (8 episodes)', 'eval/turnover') |   ('b (8 episodes)', 'eval/sharpe_ratio') |   ('b (8 episodes)', 'eval/max_drawdown') |
|-------:|--------------------------------------------------:|-------------------------------------:|-----------------------------------------:|-----------------------------------------:|---------------------------------------------------:|--------------------------------------:|------------------------------------------:|------------------------------------------:|
|      0 |                                           -0.0371 |                              85.0406 |                                   0.6135 |                                  -0.2768 |                                            -0.0926 |                               50.3619 |                                    0.1998 |                                   -0.1896 |
|      1 |                                           -0.0389 |                             102.548  |                                   0.5965 |                                  -0.2364 |                                             0.0062 |                               35.936  |                                    0.9846 |                                   -0.2243 |
|      2 |                                           -0.0019 |                              38.0229 |                                   0.7584 |                                  -0.2643 |                                            -0.0331 |                               11.4706 |                                    0.6606 |                                   -0.212  |
|      3 |                                            0.0318 |                             104.077  |                                   1.0568 |                                  -0.2285 |                                            -0.0389 |                               17.8049 |                                    0.8389 |                                   -0.1323 |
|      4 |                                           -0.0326 |                              99.2946 |                                   0.6273 |                                  -0.2876 |                                             0.0165 |                               39.666  |                                    0.9352 |                                   -0.2536 |
|      5 |                                            0.0132 |                              44.9408 |                                   0.73   |                                  -0.3055 |                                            -0.068  |                               42.8488 |                                    0.3718 |                                   -0.2978 |
|      6 |                                           -0.0835 |                              61.3761 |                                   0.2617 |                                  -0.1781 |                                            -0.0142 |                               13.5739 |                                    0.9079 |                                   -0.1811 |
|      7 |                                           -0.0156 |                              71.2892 |                                   0.8572 |                                  -0.2273 |                                            -0.0123 |                                5.2204 |                                    0.721  |                                   -0.2241 |
|      8 |                                           -0.0025 |                              90.5851 |                                   1.1505 |                                  -0.1212 |                                            -0.0448 |                               38.1161 |                                    0.8223 |                                   -0.0764 |
|      9 |                                            0.0067 |                              62.8326 |                                   0.9469 |                                  -0.16   |                                            -0.0667 |                               36.3883 |                                    0.7694 |                                   -0.0553 |

### Paired difference B - A over seeds (last epoch)

|                            |   mean A |   mean B |   std A |   std B |   IQM A |   IQM B |   mean B-A |   CI low |   CI high |   P(B>A) |
|:---------------------------|---------:|---------:|--------:|--------:|--------:|--------:|-----------:|---------:|----------:|---------:|
| eval/excess_log_return_ann |  -0.0161 |  -0.0348 |  0.0331 |  0.0347 | -0.0139 | -0.035  |    -0.0187 |  -0.05   |    0.0153 |      0.4 |
| eval/turnover              |  76.0006 |  29.1387 | 23.9131 | 15.5761 | 78.403  | 30.2476 |   -46.862  | -61.1196 |  -32.1473 |      0   |
| eval/sharpe_ratio          |   0.7599 |   0.7211 |  0.2582 |  0.2525 |  0.7556 |  0.7867 |    -0.0387 |  -0.2327 |    0.1825 |      0.3 |
| eval/max_drawdown          |  -0.2286 |  -0.1847 |  0.0595 |  0.0765 | -0.2352 | -0.1939 |     0.0439 |   0.0214 |    0.0684 |      0.9 |

Decision rule (excess-return CI above 0): FAIL

### Per epoch over seeds: mean and std of the excess return, mean turnover

|   epoch |   ('excess_mean', 'a') |   ('excess_mean', 'b') |   ('excess_std', 'a') |   ('excess_std', 'b') |   ('excess_iqm', 'a') |   ('excess_iqm', 'b') |   ('turnover', 'a') |   ('turnover', 'b') |
|--------:|-----------------------:|-----------------------:|----------------------:|----------------------:|----------------------:|----------------------:|--------------------:|--------------------:|
|       0 |                -0.0274 |                -0.0366 |                0.0534 |                0.0379 |               -0.0235 |               -0.0352 |             20.167  |             15.6907 |
|       1 |                -0.0128 |                -0.0149 |                0.0273 |                0.046  |               -0.0105 |               -0.0145 |             30.5168 |             13.9612 |
|       2 |                -0.0317 |                -0.0216 |                0.0329 |                0.0647 |               -0.0313 |               -0.0193 |             39.0348 |             17.1065 |
|       3 |                -0.0146 |                -0.0278 |                0.0594 |                0.062  |               -0.0211 |               -0.0235 |             47.2893 |             17.3486 |
|       4 |                -0.0213 |                -0.0209 |                0.0426 |                0.0519 |               -0.0263 |               -0.0228 |             41.6983 |             22.2256 |
|       5 |                -0.0184 |                -0.0392 |                0.042  |                0.0541 |               -0.016  |               -0.0364 |             46.6632 |             21.884  |
|       6 |                -0.0173 |                -0.0546 |                0.0413 |                0.0496 |               -0.0165 |               -0.0555 |             56.6545 |             19.6433 |
|       7 |                -0.0044 |                -0.0545 |                0.0419 |                0.0396 |               -0.0106 |               -0.047  |             57.6333 |             26.33   |
|       8 |                -0.0095 |                -0.0233 |                0.0419 |                0.0426 |               -0.0093 |               -0.03   |             53.7372 |             23.6218 |
|       9 |                -0.0025 |                -0.0434 |                0.0388 |                0.0483 |               -0.0046 |               -0.0497 |             60.7001 |             23.2013 |
|      10 |                 0.0032 |                -0.0257 |                0.0238 |                0.0244 |                0.0033 |               -0.0264 |             61.402  |             18.3612 |
|      11 |                 0.0025 |                -0.0266 |                0.0399 |                0.031  |                0.0129 |               -0.0253 |             62.8704 |             27.3802 |
|      12 |                 0.0006 |                -0.028  |                0.0387 |                0.0272 |                0.003  |               -0.0254 |             61.739  |             20.5867 |
|      13 |                 0.0012 |                -0.0216 |                0.0331 |                0.04   |                0.0093 |               -0.0214 |             60.8284 |             23.9891 |
|      14 |                -0.0223 |                -0.0332 |                0.0314 |                0.0293 |               -0.0199 |               -0.0319 |             74.8765 |             27.5456 |
|      15 |                -0.0078 |                -0.0257 |                0.0317 |                0.0357 |               -0.0093 |               -0.0239 |             68.9345 |             24.1125 |
|      16 |                -0.0103 |                -0.032  |                0.0398 |                0.0346 |               -0.0139 |               -0.0282 |             74.6645 |             35.0676 |
|      17 |                -0.0088 |                -0.044  |                0.0342 |                0.0285 |               -0.0037 |               -0.0405 |             77.6269 |             30.4088 |
|      18 |                -0.0144 |                -0.0242 |                0.0278 |                0.0353 |               -0.0133 |               -0.0223 |             71.8408 |             26.0522 |
|      19 |                -0.0081 |                -0.037  |                0.0375 |                0.0425 |               -0.0054 |               -0.0358 |             71.7305 |             26.2431 |
|      20 |                -0.0108 |                -0.0376 |                0.031  |                0.0368 |               -0.0061 |               -0.0343 |             69.0224 |             27.8732 |
|      21 |                -0.0123 |                -0.0362 |                0.033  |                0.0397 |               -0.0091 |               -0.0238 |             85.816  |             19.9435 |
|      22 |                -0.0025 |                -0.0323 |                0.0348 |                0.0407 |               -0.0034 |               -0.033  |             65.0727 |             30.9265 |
|      23 |                -0.0056 |                -0.0439 |                0.0289 |                0.0274 |               -0.0061 |               -0.0339 |             67.4062 |             22.3081 |
|      24 |                -0.0161 |                -0.0348 |                0.0331 |                0.0347 |               -0.0139 |               -0.035  |             76.0006 |             29.1387 |

### Mean time per epoch (s)

| arm   |   timer/train/sampling_time |   timer/train/training_time |   timer/eval/time |   epoch_time |
|:------|----------------------------:|----------------------------:|------------------:|-------------:|
| a     |                         6.7 |                        24.4 |              10.3 |         41.3 |
| b     |                         7.1 |                        24.3 |              10.2 |         41.6 |
