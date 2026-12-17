"""Compare the two arms of the turnover experiment (#98) run by compare_configs.

Arm a: train_multi_etf (0 bps). Arm b: the same, trained with 10 bps costs. Both are
evaluated at 0 bps. Net excess = excess - turnover x 0.001 (10 bps per unit traded).
The runs logged Sharpe with 365 periods (before #101); it is rescaled to 252 here.
"""
import glob, json, os, sys
import numpy as np, pandas as pd, omegaconf
import config.run  # noqa: F401  registers the config schemas
from hydra import compose, initialize_config_dir
from evaluation.compare import iqm, paired_stats
from quant.baselines import evaluate_baselines

root = sys.argv[1]
rows = []
for arm in ("a", "b"):
    for path in sorted(glob.glob(f"{root}/{arm}/seed_*/wandb/latest-run/files/metrics.jsonl")):
        seed = int(path.split("seed_")[1].split("/")[0])
        for line in open(path):
            r = json.loads(line); r.update(arm=arm, seed=seed); rows.append(r)
df = pd.DataFrame(rows)
df["eval/sharpe_ratio"] *= np.sqrt(252 / 365)
df["net_excess"] = df["eval/excess_log_return_ann"] - df["eval/turnover"] * 0.001
keys = ["eval/excess_log_return_ann", "net_excess", "eval/turnover", "eval/sharpe_ratio", "eval/max_drawdown"]
last = df[df.epoch == df.epoch.max()].set_index(["arm", "seed"])[keys]
a, b = last.loc["a"].sort_index(), last.loc["b"].sort_index()
assert list(a.index) == list(b.index) == list(range(10)), "need seeds 0-9 in both arms"

print("## Last epoch per seed\n")
print(pd.concat({"a (0 bps)": a, "b (10 bps)": b}, axis=1).round(4).to_markdown())
print("\n## Paired difference B - A over seeds (last epoch)\n")
stats = {k: paired_stats(a[k].to_numpy(), b[k].to_numpy()) for k in keys}
table = pd.DataFrame({k: {"mean A": a[k].mean(), "mean B": b[k].mean(), "IQM A": s["iqm_a"], "IQM B": s["iqm_b"],
                          "mean B-A": s["mean_diff"], "CI low": s["diff_ci_low"], "CI high": s["diff_ci_high"],
                          "P(B>A)": s["prob_improvement"]} for k, s in stats.items()}).T
print(table.round(4).to_markdown())
net, gross = stats["net_excess"], stats["eval/excess_log_return_ann"]
adopt = net["diff_ci_low"] > 0 and gross["diff_ci_high"] >= 0
print(f"\nDecision rule (net CI above 0, gross not worse beyond noise): {'PASS' if adopt else 'FAIL'}")

print("\n## Per epoch over seeds: mean excess, net excess and turnover\n")
curve = df.groupby(["epoch", "arm"])[["eval/excess_log_return_ann", "net_excess", "eval/turnover"]].mean().unstack("arm")
print(curve.round(4).to_markdown())

with initialize_config_dir(version_base=None, config_dir=os.path.abspath("src/cfg")):
    cfg = omegaconf.OmegaConf.to_object(compose(config_name="train_multi_etf"))
base = evaluate_baselines(cfg.evaluation, 0, "cpu")
names = sorted({k.split("/")[1] for k in base})
bt = pd.DataFrame({m: [base[f"baseline/{n}/{m}"] for n in names] for m in ["excess_log_return_ann", "turnover", "sharpe_ratio", "max_drawdown"]}, index=names)
bt.insert(1, "net_excess", bt.excess_log_return_ann - bt.turnover * 0.001)
print("\n## Baselines on the same validation split\n"); print(bt.round(4).to_markdown())
