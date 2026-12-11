"""Aggregate Phase 1 runs and recompute the baselines on the same validation split."""
import glob, json, os, sys
import numpy as np, pandas as pd, omegaconf
import config.run  # noqa: F401  registers the config schemas
from hydra import compose, initialize_config_dir
from evaluation.compare import iqm
from quant.baselines import evaluate_baselines

root = sys.argv[1]
rows = []
for path in sorted(glob.glob(f"{root}/seed_*/wandb/offline-run-*/files/metrics.jsonl")):
    seed = int(path.split("seed_")[1].split("/")[0])
    for line in open(path):
        r = json.loads(line); r["seed"] = seed; rows.append(r)
df = pd.DataFrame(rows)
keys = ["eval/excess_log_return_ann", "eval/excess_log_return_ann_iqm", "eval/sharpe_ratio", "eval/max_drawdown", "eval/turnover"]
last = df[df.epoch == df.epoch.max()].set_index("seed")[keys]
print("## Last epoch per seed\n"); print(last.round(4).to_markdown())
print("\n## Across seeds (last epoch)\n")
summary = pd.DataFrame({"mean": last.mean(), "std": last.std(), "IQM": last.apply(lambda c: iqm(c.to_numpy())), "min": last.min(), "max": last.max()})
print(summary.round(4).to_markdown())
curve = df.groupby("epoch")["eval/excess_log_return_ann"].agg(["mean", "std", lambda c: iqm(c.to_numpy())]).rename(columns={"<lambda_0>": "IQM"})
print("\n## eval/excess_log_return_ann per epoch over seeds\n"); print(curve.round(4).to_markdown())
best = df.groupby("seed")["eval/excess_log_return_ann"].max()
print(f"\nBest epoch per seed (selected on validation, optimistic): mean {best.mean():.4f}, IQM {iqm(best.to_numpy()):.4f}")
print(f"Share of seed-epochs above 0: {(df['eval/excess_log_return_ann'] > 0).mean():.2%}")
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("src/cfg")):
    cfg = omegaconf.OmegaConf.to_object(compose(config_name="train_multi_etf"))
b = evaluate_baselines(cfg.evaluation, 0, "cpu")
names = sorted({k.split("/")[1] for k in b})
table = pd.DataFrame({m: [b[f"baseline/{n}/{m}"] for n in names] for m in ["excess_log_return_ann", "sharpe_ratio", "max_drawdown", "turnover"]}, index=names)
print("\n## Baselines on the same validation split\n"); print(table.round(4).to_markdown())
