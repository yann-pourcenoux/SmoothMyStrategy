"""Compare two training configs over paired seeds.

Runs config A and config B with seeds 0..N-1 in parallel. Seed s is the same in both
arms, so each pair shares its data order and initialisation, and the difference
B - A per seed removes much of the seed noise. Reports, for the chosen metric at the
last epoch: the interquartile mean (IQM) per arm, the mean paired difference with a
bootstrap 95% confidence interval, and the share of seeds where B beats A.

Example:
    uv run compare_configs --config-name train_single_ticker --seeds 5 \\
        --a training.optimizer.actor_lr=1e-2 --b training.optimizer.actor_lr=3e-4
"""

import argparse
import concurrent.futures
import glob
import json
import os
import subprocess
import sys

import numpy as np


def iqm(values: np.ndarray) -> float:
    """Mean of the middle 50% of the values (the 25% trimmed mean)."""
    values = np.sort(values)
    quarter = len(values) // 4
    return float(values[quarter : len(values) - quarter].mean())


def paired_stats(
    a: np.ndarray, b: np.ndarray, num_bootstrap: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Statistics of the paired difference B - A over seeds.

    Returns:
        IQM of each arm, mean difference with a percentile bootstrap 95% CI over seeds,
        and the share of seeds where B > A with its bootstrap 95% CI.
    """
    diff = b - a
    rng = np.random.default_rng(seed)
    samples = diff[rng.integers(0, len(diff), size=(num_bootstrap, len(diff)))]
    means = samples.mean(axis=1)
    wins = (samples > 0).mean(axis=1)
    return {
        "iqm_a": iqm(a),
        "iqm_b": iqm(b),
        "mean_diff": float(diff.mean()),
        "diff_ci_low": float(np.percentile(means, 2.5)),
        "diff_ci_high": float(np.percentile(means, 97.5)),
        "prob_improvement": float((diff > 0).mean()),
        "prob_improvement_ci_low": float(np.percentile(wins, 2.5)),
        "prob_improvement_ci_high": float(np.percentile(wins, 97.5)),
    }


def last_metric(run_dir: str, metric: str) -> float:
    """Return the last logged value of ``metric`` from the newest run under run_dir."""
    # wandb/latest-run links to a run folder, so resolve links before counting
    paths = {
        os.path.realpath(path)
        for path in glob.glob(os.path.join(run_dir, "**", "metrics.jsonl"), recursive=True)
    }
    if not paths:
        raise FileNotFoundError(f"No metrics.jsonl under {run_dir}")
    path = max(paths, key=os.path.getmtime)
    with open(path) as file:
        values = [record[metric] for line in file if metric in (record := json.loads(line))]
    if not values:
        raise KeyError(f"{metric} was never logged in {path}")
    return float(values[-1])


def train(config_name: str, overrides: list[str], seed: int, run_dir: str, threads: int) -> None:
    """Run one training in a subprocess; its output goes to run_dir/train.log."""
    os.makedirs(run_dir, exist_ok=True)
    command = [
        os.path.join(os.path.dirname(sys.executable), "run_training"),
        f"--config-name={config_name}",
        *overrides,
        f"run_parameters.seed={seed}",
        "logging.online=false",
        f"logging.logging_directory={run_dir}",
        f"hydra.run.dir={run_dir}/hydra",
    ]
    env = os.environ | {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    with open(os.path.join(run_dir, "train.log"), "w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main() -> None:
    """Parse arguments, run both arms over paired seeds and print the comparison."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--a", nargs="*", default=[], help="Hydra overrides of arm A")
    parser.add_argument("--b", nargs="*", default=[], help="Hydra overrides of arm B")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--metric", default="eval/excess_log_return_ann")
    parser.add_argument("--output-dir", default="outputs/compare")
    parser.add_argument("--threads", type=int, default=2, help="Torch threads per run")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    arms = {"a": args.a, "b": args.b}
    run_dirs = {
        (arm, seed): os.path.join(args.output_dir, arm, f"seed_{seed}")
        for arm in arms
        for seed in range(args.seeds)
    }
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(train, args.config_name, arms[arm], seed, run_dir, args.threads)
            for (arm, seed), run_dir in run_dirs.items()
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()

    results = {
        arm: np.array([last_metric(run_dirs[arm, s], args.metric) for s in range(args.seeds)])
        for arm in arms
    }
    stats = paired_stats(results["a"], results["b"])
    print(f"{args.metric}, last epoch, {args.seeds} paired seeds")
    for arm in arms:
        print(f"  {arm}: {' '.join(arms[arm]) or '(base config)'}")
        print(f"     per seed: {np.round(results[arm], 4).tolist()}  IQM {stats[f'iqm_{arm}']:.4f}")
    print(
        f"  B - A: mean {stats['mean_diff']:.4f}, "
        f"95% CI [{stats['diff_ci_low']:.4f}, {stats['diff_ci_high']:.4f}]"
    )
    print(
        f"  P(B > A): {stats['prob_improvement']:.2f}, "
        f"95% CI [{stats['prob_improvement_ci_low']:.2f}, {stats['prob_improvement_ci_high']:.2f}]"
    )
