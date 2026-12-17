"""Compare add-one-in feature ablations with the base arm over paired seeds (#42).

Usage: ablation_analyse.py <root>, where <root>/a holds the base arm and every other
<root>/<arm> one ablation, each with seed_0..seed_9. Net excess = excess - turnover x
0.001 (10 bps per unit traded). Phase 2 rule: adopt a group only if the paired 95% CI
of the excess-return difference at 10 bps (net) is above 0.
"""
import glob, json, os, sys
import pandas as pd
from evaluation.compare import paired_stats

root = sys.argv[1]
rows = []
arms = sorted(os.path.basename(d) for d in glob.glob(f"{root}/*") if glob.glob(f"{d}/seed_*"))
for arm in arms:
    for path in sorted(glob.glob(f"{root}/{arm}/seed_*/wandb/latest-run/files/metrics.jsonl")):
        seed = int(path.split("seed_")[1].split("/")[0])
        for line in open(path):
            r = json.loads(line); r.update(arm=arm, seed=seed); rows.append(r)
df = pd.DataFrame(rows)
df["net_excess"] = df["eval/excess_log_return_ann"] - df["eval/turnover"] * 0.001
keys = ["eval/excess_log_return_ann", "net_excess", "eval/turnover", "eval/sharpe_ratio", "eval/max_drawdown"]
last = df[df.epoch == df.epoch.max()].set_index(["arm", "seed"])[keys]
base = last.loc["a"].sort_index()
assert list(base.index) == list(range(10)), "need seeds 0-9 in the base arm"

print("## Last epoch, mean over seeds\n")
print(last.groupby("arm").mean().round(4).to_markdown())
for arm in arms[1:]:
    other = last.loc[arm].sort_index()
    assert list(other.index) == list(range(10)), f"need seeds 0-9 in arm {arm}"
    print(f"\n## {arm} - a, paired over seeds (last epoch)\n")
    table = {}
    for k in keys:
        s = paired_stats(base[k].to_numpy(), other[k].to_numpy())
        table[k] = {"mean a": base[k].mean(), f"mean {arm}": other[k].mean(), "mean diff": s["mean_diff"],
                    "CI low": s["diff_ci_low"], "CI high": s["diff_ci_high"], "P(better)": s["prob_improvement"]}
    print(pd.DataFrame(table).T.round(4).to_markdown())
    net = table["net_excess"]
    print(f"\nPhase 2 rule (net excess CI above 0): {'PASS' if net['CI low'] > 0 else 'FAIL'}; "
          f"gross excess CI [{table['eval/excess_log_return_ann']['CI low']:.4f}, {table['eval/excess_log_return_ann']['CI high']:.4f}]")
print("\n## Mean excess return per epoch over seeds\n")
print(df.pivot_table(index="epoch", columns="arm", values="eval/excess_log_return_ann").round(4).to_markdown())
