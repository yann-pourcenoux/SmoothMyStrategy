# Training with transaction costs (December 2026)

Does training with 10 bps costs cut the agent's turnover without hurting its return (issue #98)?

## Setup

- **Question:** the Phase 1 agent turns its portfolio over about 89 times a year. Does a 10 bps cost on every trade during training (`training.environment.transaction_cost_bps=10`) teach it to trade less?
- **Arms:** a = `train_multi_etf`, trained at 0 bps; b = the same, trained at 10 bps. Both are evaluated at 0 bps, so the excess return compares with Phase 1. Commit `bbcf63b` for both, the Phase 1 training code.
- **Seeds:** 0 to 9 per arm, paired, one torch thread each.
- **Evaluation:** validation pool over the validation split (2018-10-01 to 2021-12-31), 16 fixed subsets of 10 ETFs.
- **Net excess** = excess − turnover × 0.001, the excess return after paying 10 bps on every unit traded.
- **Sharpe:** the runs logged Sharpe with 365 periods (before #101). The tables rescale it to 252 trading days.
- **Price store:** downloaded on 2026-12-16, so arm a does not reproduce the Phase 1 numbers. See "Baseline arm against Phase 1".
- **To reproduce,** from the repo root at `bbcf63b`:
  - `uv run compare_configs --config-name train_multi_etf --seeds 10 --jobs 8 --threads 1 --output-dir <out> --a --b training.environment.transaction_cost_bps=10` to train. Keep `--jobs` at 8 or fewer on a 31 GB machine; 20 parallel runs ran out of memory.
  - `uv run python docs/research/turnover/turnover_analyse.py <out>`, on current main, to produce the tables below.

## Result

- **Decision rule fails.** The rule was to adopt training costs if net excess improves with a CI above 0 and gross excess does not get worse beyond noise.
  - Net excess is unchanged: difference −0.001, 95% CI [−0.018, +0.016], P(B > A) = 0.5.
  - Gross excess: difference −0.008, CI [−0.030, +0.013].
  - The default stays at 0 bps.
- **Costs during training barely cut turnover.** Turnover drops from 75× to 68× a year: difference −7, CI [−14, −0.2]. The agent keeps churning.
  - A plausible reason is that the penalty is small next to the reward noise. At 70× turnover, 10 bps costs about 0.0003 per day, against daily excess returns of the order of 0.01.
  - With a fixed entropy weight of 0.05, the actor's mean action may also move a lot from day to day for little reward.
- **Both arms stay at equal weight** before costs: mean excess −0.006 (a) and −0.015 (b). After 10 bps costs both lose about 8% a year. Top-3 momentum keeps +0.029 gross and +0.023 net.
- **Comparison with #113:** training on 8 episodes per epoch cut turnover from 76× to 29× (`docs/research/batch_episodes/`). It is a much stronger lever on churn than training costs.

## Baseline arm against Phase 1

Arm a uses Phase 1's config and seeds, but not its numbers: mean excess −0.006 against +0.002, and turnover 75× against 89×. Seed 0 gives +0.008 against −0.036. The price store was downloaded again on 2026-12-16, and Yahoo's adjusted prices change over time. A small change in the data changes every training path. Runs themselves are deterministic: a second run of seed 0 matched the first in every metric of all 25 epochs, with a difference of exactly 0.

## Tables

The tables below are the output of `turnover_analyse.py`.

### Last epoch per seed

|   seed |   ('a (0 bps)', 'eval/excess_log_return_ann') |   ('a (0 bps)', 'net_excess') |   ('a (0 bps)', 'eval/turnover') |   ('a (0 bps)', 'eval/sharpe_ratio') |   ('a (0 bps)', 'eval/max_drawdown') |   ('b (10 bps)', 'eval/excess_log_return_ann') |   ('b (10 bps)', 'net_excess') |   ('b (10 bps)', 'eval/turnover') |   ('b (10 bps)', 'eval/sharpe_ratio') |   ('b (10 bps)', 'eval/max_drawdown') |
|-------:|----------------------------------------------:|------------------------------:|---------------------------------:|-------------------------------------:|-------------------------------------:|-----------------------------------------------:|-------------------------------:|----------------------------------:|--------------------------------------:|--------------------------------------:|
|      0 |                                        0.0078 |                       -0.0547 |                          62.517  |                               0.7387 |                              -0.309  |                                         0.0204 |                        -0.0315 |                           51.9405 |                                0.8008 |                               -0.2973 |
|      1 |                                       -0.0264 |                       -0.1008 |                          74.3922 |                               0.6409 |                              -0.2707 |                                        -0.0127 |                        -0.0843 |                           71.5546 |                                0.8975 |                               -0.1947 |
|      2 |                                       -0.0149 |                       -0.1076 |                          92.7285 |                               0.7115 |                              -0.2938 |                                        -0.0542 |                        -0.1337 |                           79.4694 |                                0.418  |                               -0.3213 |
|      3 |                                       -0.0259 |                       -0.1337 |                         107.711  |                               0.7051 |                              -0.1359 |                                         0.0159 |                        -0.1018 |                          117.678  |                                0.9725 |                               -0.1187 |
|      4 |                                       -0.0299 |                       -0.0689 |                          38.9193 |                               0.6984 |                              -0.2353 |                                        -0.0074 |                        -0.0577 |                           50.3465 |                                0.8097 |                               -0.2334 |
|      5 |                                       -0.0175 |                       -0.078  |                          60.5649 |                               0.7184 |                              -0.1925 |                                        -0.0802 |                        -0.1173 |                           37.1509 |                                0.3042 |                               -0.1812 |
|      6 |                                       -0.0617 |                       -0.131  |                          69.3682 |                               0.4384 |                              -0.2502 |                                        -0.0315 |                        -0.0872 |                           55.7687 |                                0.6398 |                               -0.2283 |
|      7 |                                        0.0288 |                       -0.0108 |                          39.5643 |                               1.448  |                              -0.0913 |                                        -0.02   |                        -0.0416 |                           21.6492 |                                0.916  |                               -0.1392 |
|      8 |                                        0.0772 |                       -0.0049 |                          82.0602 |                               1.3051 |                              -0.2001 |                                         0.0569 |                        -0.0236 |                           80.4543 |                                1.2694 |                               -0.1674 |
|      9 |                                       -0.0018 |                       -0.1254 |                         123.598  |                               0.8831 |                              -0.1578 |                                        -0.0338 |                        -0.1465 |                          112.629  |                                0.6515 |                               -0.1738 |

### Paired difference B - A over seeds (last epoch)

|                            |   mean A |   mean B |   IQM A |   IQM B |   mean B-A |   CI low |   CI high |   P(B>A) |
|:---------------------------|---------:|---------:|--------:|--------:|-----------:|---------:|----------:|---------:|
| eval/excess_log_return_ann |  -0.0064 |  -0.0147 | -0.0131 | -0.0149 |    -0.0082 |  -0.0299 |    0.0129 |      0.5 |
| net_excess                 |  -0.0816 |  -0.0825 | -0.0892 | -0.0817 |    -0.0009 |  -0.0179 |    0.0164 |      0.5 |
| eval/turnover              |  75.1423 |  67.8642 | 73.6052 | 64.9223 |    -7.2781 | -13.747  |   -0.1735 |      0.2 |
| eval/sharpe_ratio          |   0.8288 |   0.7679 |  0.7425 |  0.7859 |    -0.0608 |  -0.2335 |    0.1034 |      0.5 |
| eval/max_drawdown          |  -0.2137 |  -0.2055 | -0.2178 | -0.1965 |     0.0082 |  -0.0116 |    0.0292 |      0.7 |

Decision rule (net CI above 0, gross not worse beyond noise): FAIL

### Per epoch over seeds: mean excess, net excess and turnover

|   epoch |   ('eval/excess_log_return_ann', 'a') |   ('eval/excess_log_return_ann', 'b') |   ('net_excess', 'a') |   ('net_excess', 'b') |   ('eval/turnover', 'a') |   ('eval/turnover', 'b') |
|--------:|--------------------------------------:|--------------------------------------:|----------------------:|----------------------:|-------------------------:|-------------------------:|
|       0 |                               -0.0293 |                               -0.0269 |               -0.0508 |               -0.0477 |                  21.5048 |                  20.8393 |
|       1 |                               -0.0133 |                               -0.0195 |               -0.0378 |               -0.0424 |                  24.5335 |                  22.8917 |
|       2 |                               -0.025  |                               -0.023  |               -0.0632 |               -0.0569 |                  38.1711 |                  33.92   |
|       3 |                                0      |                               -0.0058 |               -0.0387 |               -0.043  |                  38.7334 |                  37.2071 |
|       4 |                               -0.0176 |                               -0.0208 |               -0.0585 |               -0.0589 |                  40.9044 |                  38.0602 |
|       5 |                               -0.0266 |                               -0.0196 |               -0.0657 |               -0.055  |                  39.1422 |                  35.4718 |
|       6 |                               -0.0142 |                               -0.0059 |               -0.0613 |               -0.0515 |                  47.058  |                  45.6769 |
|       7 |                               -0.0203 |                               -0.0108 |               -0.0703 |               -0.0605 |                  50.0566 |                  49.7325 |
|       8 |                               -0.0101 |                               -0.0019 |               -0.0642 |               -0.0546 |                  54.1061 |                  52.6956 |
|       9 |                               -0.0026 |                                0.0067 |               -0.0625 |               -0.0526 |                  59.8536 |                  59.215  |
|      10 |                               -0.0035 |                                0.0029 |               -0.0721 |               -0.0643 |                  68.5484 |                  67.1294 |
|      11 |                               -0.0121 |                               -0.0137 |               -0.081  |               -0.0815 |                  68.9292 |                  67.8822 |
|      12 |                               -0.0004 |                               -0.0026 |               -0.0698 |               -0.0679 |                  69.4343 |                  65.3265 |
|      13 |                               -0.0033 |                               -0.0024 |               -0.0682 |               -0.0672 |                  64.9365 |                  64.783  |
|      14 |                                0.0023 |                                0.0001 |               -0.0711 |               -0.0697 |                  73.4363 |                  69.7854 |
|      15 |                                0.0076 |                               -0.0022 |               -0.0571 |               -0.067  |                  64.7153 |                  64.8029 |
|      16 |                                0.0065 |                                0.0048 |               -0.0627 |               -0.0618 |                  69.2084 |                  66.515  |
|      17 |                               -0.0024 |                               -0.0063 |               -0.0802 |               -0.0832 |                  77.8303 |                  76.9093 |
|      18 |                               -0.0052 |                               -0.0053 |               -0.0754 |               -0.0746 |                  70.2308 |                  69.3377 |
|      19 |                               -0.0061 |                               -0.0112 |               -0.0745 |               -0.0782 |                  68.4312 |                  66.9898 |
|      20 |                                0.0017 |                                0.0003 |               -0.0605 |               -0.0642 |                  62.2479 |                  64.5139 |
|      21 |                               -0.0059 |                               -0.0127 |               -0.074  |               -0.0768 |                  68.0669 |                  64.1241 |
|      22 |                               -0.013  |                               -0.0179 |               -0.0728 |               -0.0734 |                  59.8131 |                  55.4772 |
|      23 |                               -0.0035 |                               -0.0145 |               -0.0759 |               -0.0841 |                  72.4291 |                  69.5834 |
|      24 |                               -0.0064 |                               -0.0147 |               -0.0816 |               -0.0825 |                  75.1423 |                  67.8642 |

### Baselines on the same validation split

|                       |   excess_log_return_ann |   net_excess |   turnover |   sharpe_ratio |   max_drawdown |
|:----------------------|------------------------:|-------------:|-----------:|---------------:|---------------:|
| buy_and_hold          |                 -0.0021 |      -0.0021 |     0      |         0.7122 |        -0.3373 |
| cash                  |                 -0.1102 |      -0.1105 |     0.3077 |        -0.252  |        -0      |
| equal_weight_daily    |                  0      |      -0.0016 |     1.5633 |         0.7056 |        -0.3469 |
| equal_weight_monthly  |                 -0.0019 |      -0.0022 |     0.3308 |         0.701  |        -0.3441 |
| inverse_vol_monthly   |                 -0.0146 |      -0.0157 |     1.1066 |         0.7469 |        -0.2998 |
| momentum_top3_monthly |                  0.0287 |       0.0228 |     5.9224 |         0.8417 |        -0.3143 |
| trend_monthly         |                 -0.0847 |      -0.0866 |     1.8916 |         0.2586 |        -0.2926 |
