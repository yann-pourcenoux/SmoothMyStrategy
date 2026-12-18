# Phase 3: architecture (December 2026)

Upgrades to the model, one step at a time in roadmap order (#43). Each step is compared with the previous winner over 10 paired seeds.

## Common setup

- **Base:** `train_multi_etf` after Phase 2, with features `log_return_1..9` plus the cross-sectional momentum z-scores (`docs/research/phase2/`). It keeps `batch_size=1`, trains at 0 bps, and uses a fixed alpha of 0.05.
- **Base arm:** the runs of Phase 2's xs_momentum arm. The default config at `9d1a27f` and `8f2995b` reproduces them bit for bit (seed 0 rerun at each commit), so every step reuses them as arm a.
- **Evaluation:** validation pool over the validation split, 16 fixed subsets, at 0 bps. Net excess = excess − turnover × 0.001.
- **Rule:** adopt a step if the paired 95% CI of the net-excess difference is above 0, as in Phase 2.
- **Analysis:** `uv run python docs/research/phase2/ablation_analyse.py <root>`, where `<root>/a` holds the base and each other folder one arm. `docs/research/phase3/ensemble_arms.sh` evaluates seed ensembles.

## Step 1: stability (#67)

**Arms** at commit `9d1a27f`:

| arm | change |
|---|---|
| layer_norm | `agent.layer_norm=true`: LayerNorm after every hidden layer of actor and critic (#122) |
| critics5 | `training.loss.num_qvalue_nets=5`: 5 critics, target = their minimum (#122) |
| layer_norm_critics5 | both |

**Result: nothing is adopted.**

| B − A over 10 paired seeds | gross excess | net excess (10 bps) | turnover | seed std of excess |
|---|---|---|---|---|
| base (a) | | | | 0.040 |
| layer_norm | −0.011 [−0.038, +0.017] | −0.002 [−0.033, +0.027] | −8 [−18, −1] | 0.037 |
| critics5 | −0.013 [−0.037, +0.012] | −0.006 [−0.028, +0.017] | −7 [−13, −0.3] | 0.047 |
| layer_norm_critics5 | −0.010 [−0.033, +0.014] | −0.005 [−0.029, +0.017] | −5 [−16, +5] | 0.026 |

- **No arm passes the rule,** and every point estimate is below the base. The base averages +0.008 gross excess; the arms average −0.005 to −0.003.
- **Stability does not clearly improve.** LayerNorm with 5 critics has the lowest seed std (0.026 against 0.040). With 10 seeds per arm that is not significant: the variance ratio is 2.4, against a 5% critical value of about 4.0 for F(9, 9).
- **Seed ensembles** (#123; two per arm, seeds 0–4 and 5–9, mean action of 5 actors):

| arm | seeds | members' mean excess | ensemble excess | members' mean turnover | ensemble turnover |
|---|---|---|---|---|---|
| a | 0–4 | −0.014 | −0.017 | 53 | 46 |
| a | 5–9 | +0.030 | +0.076 | 41 | 24 |
| layer_norm | 0–4 | −0.008 | +0.037 | 38 | 39 |
| layer_norm | 5–9 | +0.002 | −0.002 | 40 | 36 |
| critics5 | 0–4 | −0.018 | −0.045 | 42 | 40 |
| critics5 | 5–9 | +0.008 | +0.061 | 39 | 36 |
| layer_norm_critics5 | 0–4 | −0.019 | −0.046 | 40 | 23 |
| layer_norm_critics5 | 5–9 | +0.014 | +0.035 | 44 | 27 |

  An ensemble beats its members' mean in 5 of 8 cases, by +0.013 on average, and trades less in 7 of 8. With 2 ensembles per arm and gaps of ±0.04 either way, this is suggestive at best. A seed ensemble costs nothing at training time, so it is worth evaluating at the end of the project, on the final configuration.

**Reading:** the bigger critic ensemble and LayerNorm add regularisation the small 64-unit networks don't seem to need. The seed noise (std about 0.04) comes from something these changes don't address, most likely the 25 short training episodes per run (see `docs/research/batch_episodes/`).

### Tables (step 1)

The tables below are the output of `ablation_analyse.py`.

#### Last epoch, mean over seeds

| arm                 |   eval/excess_log_return_ann |   net_excess |   eval/turnover |   eval/sharpe_ratio |   eval/max_drawdown |
|:--------------------|-----------------------------:|-------------:|----------------:|--------------------:|--------------------:|
| a                   |                       0.0078 |      -0.0393 |         47.1099 |              0.834  |             -0.2551 |
| critics5            |                      -0.0051 |      -0.0457 |         40.5381 |              0.7409 |             -0.265  |
| layer_norm          |                      -0.0028 |      -0.0416 |         38.7522 |              0.7889 |             -0.2439 |
| layer_norm_critics5 |                      -0.0025 |      -0.0442 |         41.6288 |              0.7592 |             -0.2718 |

#### critics5 - a, paired over seeds (last epoch)

|                            |   mean a |   mean critics5 |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|----------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |   0.0078 |         -0.0051 |     -0.0129 |  -0.037  |    0.0116 |         0.4 |
| net_excess                 |  -0.0393 |         -0.0457 |     -0.0063 |  -0.0278 |    0.0165 |         0.4 |
| eval/turnover              |  47.1099 |         40.5381 |     -6.5719 | -12.9871 |   -0.3054 |         0.3 |
| eval/sharpe_ratio          |   0.834  |          0.7409 |     -0.0931 |  -0.2382 |    0.0667 |         0.3 |
| eval/max_drawdown          |  -0.2551 |         -0.265  |     -0.0099 |  -0.0452 |    0.0289 |         0.4 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0370, 0.0116]

#### layer_norm - a, paired over seeds (last epoch)

|                            |   mean a |   mean layer_norm |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |   0.0078 |           -0.0028 |     -0.0106 |  -0.0382 |    0.0166 |         0.5 |
| net_excess                 |  -0.0393 |           -0.0416 |     -0.0022 |  -0.0326 |    0.0274 |         0.5 |
| eval/turnover              |  47.1099 |           38.7522 |     -8.3577 | -17.6388 |   -1.318  |         0.4 |
| eval/sharpe_ratio          |   0.834  |            0.7889 |     -0.0451 |  -0.2249 |    0.1516 |         0.5 |
| eval/max_drawdown          |  -0.2551 |           -0.2439 |      0.0112 |  -0.0284 |    0.0576 |         0.6 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0382, 0.0166]

#### layer_norm_critics5 - a, paired over seeds (last epoch)

|                            |   mean a |   mean layer_norm_critics5 |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|---------------------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |   0.0078 |                    -0.0025 |     -0.0103 |  -0.0326 |    0.0138 |         0.2 |
| net_excess                 |  -0.0393 |                    -0.0442 |     -0.0048 |  -0.0287 |    0.0173 |         0.6 |
| eval/turnover              |  47.1099 |                    41.6288 |     -5.4811 | -16.4726 |    5.1067 |         0.4 |
| eval/sharpe_ratio          |   0.834  |                     0.7592 |     -0.0749 |  -0.2267 |    0.0877 |         0.1 |
| eval/max_drawdown          |  -0.2551 |                    -0.2718 |     -0.0167 |  -0.0427 |    0.0089 |         0.3 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0326, 0.0138]

#### Mean excess return per epoch over seeds

|   epoch |       a |   critics5 |   layer_norm |   layer_norm_critics5 |
|--------:|--------:|-----------:|-------------:|----------------------:|
|       0 | -0.0276 |    -0.0236 |      -0.0108 |               -0.0086 |
|       1 | -0.0043 |     0.0047 |       0.0031 |                0.0022 |
|       2 |  0.001  |    -0.0092 |      -0.0055 |               -0.0193 |
|       3 |  0.0042 |    -0.0029 |      -0.0163 |               -0.0135 |
|       4 | -0.0068 |    -0.0076 |      -0.0126 |               -0.0186 |
|       5 |  0.0108 |     0.0129 |      -0.0089 |               -0.0106 |
|       6 |  0.0054 |     0.0066 |      -0.0096 |               -0.0019 |
|       7 |  0.0116 |     0.005  |      -0.0208 |               -0.0086 |
|       8 |  0.0227 |    -0.0045 |      -0.0123 |                0.0047 |
|       9 |  0.0135 |    -0.0007 |      -0.005  |               -0.0007 |
|      10 |  0.013  |    -0.0002 |       0.0003 |                0.0029 |
|      11 |  0.0104 |    -0.0011 |       0.0007 |                0.0126 |
|      12 |  0.0154 |     0.006  |       0.0001 |                0.0025 |
|      13 |  0.008  |     0.0018 |       0.0037 |                0.0099 |
|      14 |  0.0083 |     0.004  |      -0.0149 |                0.0086 |
|      15 |  0.0073 |     0.0032 |      -0.0116 |                0.0017 |
|      16 |  0.0144 |    -0.0013 |      -0.014  |                0.0091 |
|      17 |  0.0104 |     0.0013 |      -0.0114 |                0.0018 |
|      18 |  0.0115 |    -0.0017 |      -0.001  |                0.0011 |
|      19 |  0.0074 |    -0.0026 |       0.0033 |                0.003  |
|      20 |  0.0101 |     0.0009 |      -0.0025 |                0.0011 |
|      21 |  0.0049 |     0.0025 |      -0.0085 |               -0.0061 |
|      22 |  0.0086 |    -0.0034 |      -0.0108 |               -0.0107 |
|      23 |  0.0043 |     0.002  |      -0.0015 |               -0.0042 |
|      24 |  0.0078 |    -0.0051 |      -0.0028 |               -0.0025 |

## Step 3: attention mixer (#69)

Step 2 of the roadmap, splitting the model into encoder, mixer and head, was done earlier (#90).

**Arm** at commit `8f2995b`: `agent.mixer=attention` (#125). It replaces the mean-pool context with one self-attention layer over the ETF tokens plus a cash token: d_model 64, 4 heads, no positional encoding. The critic mixes its per-ETF inputs with its own attention layer.

**Result: not adopted.**

| B − A over 10 paired seeds | gross excess | net excess (10 bps) | turnover | seed std of excess |
|---|---|---|---|---|
| base (a) | | | | 0.040 |
| attention | −0.003 [−0.033, +0.026] | +0.012 [−0.026, +0.048] | −15 [−24, −5] | 0.034 |

- **The rule fails:** the net-excess CI includes 0, and the gross point estimate is slightly below the base.
- **Turnover falls by a third** (47× to 32× a year), which is where the positive net point estimate comes from.
- **Cost:** about 170 s per epoch against about 45 s, so each run takes 3.8× as long.
- **Reading:** letting each ETF attend to the others adds nothing on top of the cross-sectional z-scores, which already give each ETF its rank in the episode. Given the cost, the mean-pool mixer stays.

### Tables (step 3)

The tables below are the output of `ablation_analyse.py`.

#### Last epoch, mean over seeds

| arm       |   eval/excess_log_return_ann |   net_excess |   eval/turnover |   eval/sharpe_ratio |   eval/max_drawdown |
|:----------|-----------------------------:|-------------:|----------------:|--------------------:|--------------------:|
| a         |                       0.0078 |      -0.0393 |         47.1099 |              0.834  |             -0.2551 |
| attention |                       0.0046 |      -0.0276 |         32.1878 |              0.8231 |             -0.2615 |

#### attention - a, paired over seeds (last epoch)

|                            |   mean a |   mean attention |   mean diff |   CI low |   CI high |   P(better) |
|:---------------------------|---------:|-----------------:|------------:|---------:|----------:|------------:|
| eval/excess_log_return_ann |   0.0078 |           0.0046 |     -0.0031 |  -0.0328 |    0.0262 |         0.5 |
| net_excess                 |  -0.0393 |          -0.0276 |      0.0118 |  -0.0256 |    0.0483 |         0.6 |
| eval/turnover              |  47.1099 |          32.1878 |    -14.9221 | -24.3788 |   -5.4437 |         0.3 |
| eval/sharpe_ratio          |   0.834  |           0.8231 |     -0.011  |  -0.2166 |    0.1791 |         0.7 |
| eval/max_drawdown          |  -0.2551 |          -0.2615 |     -0.0064 |  -0.0586 |    0.0467 |         0.6 |

Phase 2 rule (net excess CI above 0): FAIL; gross excess CI [-0.0328, 0.0262]

#### Mean excess return per epoch over seeds

|   epoch |       a |   attention |
|--------:|--------:|------------:|
|       0 | -0.0276 |     -0.0133 |
|       1 | -0.0043 |     -0.0192 |
|       2 |  0.001  |     -0.0232 |
|       3 |  0.0042 |     -0.0088 |
|       4 | -0.0068 |     -0.0172 |
|       5 |  0.0108 |     -0.0132 |
|       6 |  0.0054 |     -0.0092 |
|       7 |  0.0116 |     -0.0008 |
|       8 |  0.0227 |     -0.0019 |
|       9 |  0.0135 |      0.0149 |
|      10 |  0.013  |      0.0048 |
|      11 |  0.0104 |      0.0055 |
|      12 |  0.0154 |      0.012  |
|      13 |  0.008  |      0.0051 |
|      14 |  0.0083 |     -0.0029 |
|      15 |  0.0073 |      0.0025 |
|      16 |  0.0144 |      0.0038 |
|      17 |  0.0104 |      0.0051 |
|      18 |  0.0115 |      0.0011 |
|      19 |  0.0074 |     -0.0149 |
|      20 |  0.0101 |     -0.0087 |
|      21 |  0.0049 |      0.0034 |
|      22 |  0.0086 |      0.002  |
|      23 |  0.0043 |      0.0015 |
|      24 |  0.0078 |      0.0046 |
