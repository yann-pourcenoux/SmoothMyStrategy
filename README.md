# Finance

## Description

This project compares methods for allocating a portfolio across ETFs, all on the same trading environment and evaluation protocol: time and ETF splits, fixed evaluation subsets, and rule-based baselines.

- **Baselines** (`src/quant/`): rule-based strategies such as equal weight, inverse volatility and momentum. Every run is read against them.
- **Learned methods** (`src/rl/`): SAC is the first one, chosen as a widely recognised starting point. More methods are planned, including other RL algorithms, direct optimisation of the portfolio return and our own designs (issue #105).

Shared pieces (environment, evaluation, baselines, `compare_configs`) are method-agnostic: any policy that writes an `action` can be evaluated and compared.

**Scope:** a fixed universe of 100 EUR-traded ETFs available on Avanza (`src/data/universes/etfs_eur.yaml`). See [docs/etf-universe.md](docs/etf-universe.md) for the list and how it was chosen.

## Project Structure

```
finance/
├── src/                    # Source code
│   ├── cfg/               # Configuration files (YAML)
│   ├── config/            # Python configuration modules
│   ├── data/              # Data handling and processing
│   ├── environment/       # Trading environment definitions
│   ├── evaluation/        # Evaluation metrics and tools
│   ├── quant/            # Quantitative trading strategies
│   ├── rl/               # Reinforcement learning implementations
│   ├── test/             # Test suite
│   └── visualization/    # Visualization tools and dashboards
├── data/                  # Raw and processed data storage
├── outputs/              # Model outputs and results
├── tools/                # Utility scripts and tools
├── resources/            # Additional resources and documentation
├── .devcontainer/       # VS Code dev container configuration
```

### Key Directories

- **src/cfg/**: Contains YAML configuration files for different experiments and models
- **src/config/**: Python modules for configuration management
- **src/data/**: Data processing pipelines, data loaders, and feature engineering
- **src/environment/**: Trading environment implementations for RL training
- **src/evaluation/**: Performance metrics and evaluation tools
- **src/quant/**: Implementation of quantitative trading strategies
- **src/rl/**: Reinforcement learning models and training pipelines
- **src/visualization/**: Tools for visualizing results and analysis

## Setup

### Install the package

You can install the package by doing the following command:

```shell
pip install -e .
```

For development (includes the `dev` dependency group), use:

```shell
uv sync
```

## Data

Prices for a universe are stored in `data/<universe>.parquet`, with a manifest in `data/<universe>.manifest.json`.

```shell
uv run run_download                                 # update every ETF of etfs_eur
uv run run_download --tickers SXR8.DE EUNK.DE       # update a subset
uv run run_download --full                          # re-download the full history
```

Later runs only fetch new days. Tickers whose adjusted prices Yahoo revised, for example after a dividend, are re-downloaded in full.

Experiment configs list their tickers under `loading.tickers`; each one must be in the universe (`loading.universe`, default `etfs_eur`).

## Environments

Both RL environments build on `BaseTradingEnv`. Configs pick one with `environment.env_class`:

- `environment.signal_action.SignalActionEnv`: the flexible env. Actions are trading signals; it buys and sells freely.
- `environment.weight_action.WeightActionEnv`: the DCA (dollar-cost averaging) env. Actions are weights; each step it spends that fraction of available cash per ETF. It never sells, by design.

Execution assumption: the observation for day t includes day t's `adj_close`, and the trade decided on day t fills at that same `adj_close`, plus the `transaction_cost_bps` cost. This approximates a market-on-close order and is slightly optimistic: a real order could not see the close before it is sent.

`environment.monthly_cash` is the monthly deposit, added to cash on the first trading day of each month. It works with both envs; `cash` is the initial capital.

## Evaluation metrics

The reward is the daily log return in excess of a daily-rebalanced equal-weight portfolio of the episode's ETFs, so 0 means "as good as equal weight". Decide on `eval/excess_log_return_ann`, the annualised mean reward. Read `eval/sharpe_ratio`, `eval/max_drawdown` and `eval/turnover` alongside it: Sharpe alone rewards sitting in cash. Transaction costs paid equal turnover times `environment.transaction_cost_bps`, which defaults to 0 (free trades) until a first baseline exists; set it, for example to 10, for realistic runs.

Each run also logs the rule-based baselines (`baseline/<name>/<metric>`) on the same evaluation split. They are computed once per evaluation config and cached in `outputs/baselines/`, keyed by that config, the price store's manifest and the source code. Delete that folder to force a recompute.

## Data splits

Every run uses fixed time splits (`SPLITS` in `src/config/run.py`), with a gap of about 3 months between them:

| Split | Period | Used by |
|-------|--------|---------|
| train | 2010-01-01 to 2018-06-30 | `training.environment` |
| validation | 2018-10-01 to 2021-12-31 | `evaluation.environment` |
| test | 2022-04-01 to latest | `evaluation.environment`, final run only |

Config validation rejects a period outside its split. Tune on validation; keep test untouched until the final run, then set `run_parameters.final_test=true` to evaluate on test.

Each split also has its own ETF pool (`pool` field in `src/data/universes/etfs_eur.yaml`): whole correlation clusters go to one pool, so no near-duplicate ETF crosses splits. A config lists a pool's tickers with `${universe_pool:etfs_eur,train}`. See [docs/etf-universe.md](docs/etf-universe.md#pools).

## Train a model

To train the default experiment, run:

```shell
uv run run_training
```

It uses `src/cfg/train_multi_etf.yaml`: training on the train pool (45 ETFs) in two-year episodes (504 days) starting at random days of the train split, 5 ETFs drawn per episode among those with prices over the episode; evaluation on the validation pool (22 ETFs) over the whole validation split, on 16 fixed subsets of 10 ETFs. Pick another config with `--config-name`, e.g. `train_single_ticker` (one ETF, 2016-07-01 to 2018-06-30).

## Compare two configs

To check whether a change helps, run both configs over the same seeds and compare the paired differences:

```shell
uv run compare_configs --config-name train_single_ticker --seeds 5 \
    --a training.optimizer.actor_lr=1e-2 --b training.optimizer.actor_lr=3e-4
```

It runs the trainings in parallel (2 torch threads each), reads the last-epoch `eval/excess_log_return_ann` (`--metric` to change it), and prints the IQM per arm, the mean difference B − A with a bootstrap 95% CI, and the share of seeds where B wins. Trust a gain only when the CI is above 0; use 5 seeds to screen and 10 to confirm.

## Test a model

To test a model, run:

```shell
run_testing --config-name=xxx
```

Don't forget top provide the `agent.model_path` element of the config.

## Evaluate a seed ensemble

To evaluate the mean action of actors trained with different seeds, run:

```shell
uv run python -m evaluation.ensemble train_multi_etf seed_0/model.pth seed_1/model.pth ...
```

It prints the metrics on the config's evaluation split. Each actor sees the features normalised with the statistics saved with it.

## Which features the actor uses

To see which observation features a saved actor relies on, run:

```shell
uv run python -m evaluation.attribution --config-name eval_single_ticker \
    policy.model_path=path/to/model.pth
```

It prints a table with one row per feature: the mean L1 change of the actions and the change in `eval/excess_log_return_ann` when that feature is shuffled across the ETFs of each date, and the mean absolute integrated gradients of the action means from the zero baseline (the normalised mean). Shuffling within a date keeps the time structure; with one ETF it changes nothing. The shuffles use `run_parameters.seed`, so the table is reproducible. Caveat: attribution shows what the policy *uses*, not what *helps*.

## Visualization and analysis of test runs

Run

```shell
streamlit run src/visualization/main.py
```
