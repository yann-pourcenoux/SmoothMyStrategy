"""Compare the two arms of the several-episodes-per-epoch experiment (#113).

Arm a: train_multi_etf (one episode per epoch). Arm b: the same with
training.environment.batch_size=8 (8 episodes per epoch). Same commit, seeds 0-9,
evaluated at 0 bps on the validation split. Usage: batch_analyse.py <dir with a/ and b/>
"""
import glob, json, sys
import pandas as pd
from evaluation.compare import iqm, paired_stats

root = sys.argv[1]
rows = []
for arm in ("a", "b"):
    for path in sorted(glob.glob(f"{root}/{arm}/seed_*/wandb/latest-run/files/metrics.jsonl")):
        seed = int(path.split("seed_")[1].split("/")[0])
        for line in open(path):
            r = json.loads(line); r.update(arm=arm, seed=seed); rows.append(r)
df = pd.DataFrame(rows)
df["epoch_time"] = df["timer/train/sampling_time"] + df["timer/train/training_time"] + df["timer/eval/time"]
keys = ["eval/excess_log_return_ann", "eval/turnover", "eval/sharpe_ratio", "eval/max_drawdown"]
last = df[df.epoch == df.epoch.max()].set_index(["arm", "seed"])[keys]
a, b = last.loc["a"].sort_index(), last.loc["b"].sort_index()
assert list(a.index) == list(b.index) == list(range(10)), "need seeds 0-9 in both arms"

print("## Last epoch per seed\n")
print(pd.concat({"a (1 episode)": a, "b (8 episodes)": b}, axis=1).round(4).to_markdown())
print("\n## Paired difference B - A over seeds (last epoch)\n")
table = {}
for k in keys:
    s = paired_stats(a[k].to_numpy(), b[k].to_numpy())
    table[k] = {"mean A": a[k].mean(), "mean B": b[k].mean(), "std A": a[k].std(), "std B": b[k].std(),
                "IQM A": s["iqm_a"], "IQM B": s["iqm_b"], "mean B-A": s["mean_diff"],
                "CI low": s["diff_ci_low"], "CI high": s["diff_ci_high"], "P(B>A)": s["prob_improvement"]}
print(pd.DataFrame(table).T.round(4).to_markdown())
excess = table["eval/excess_log_return_ann"]
print(f"\nDecision rule (excess-return CI above 0): {'PASS' if excess['CI low'] > 0 else 'FAIL'}")

print("\n## Per epoch over seeds: mean and std of the excess return, mean turnover\n")
curve = df.groupby(["epoch", "arm"]).agg(
    excess_mean=("eval/excess_log_return_ann", "mean"), excess_std=("eval/excess_log_return_ann", "std"),
    excess_iqm=("eval/excess_log_return_ann", lambda c: iqm(c.to_numpy())), turnover=("eval/turnover", "mean"),
).unstack("arm")
print(curve.round(4).to_markdown())
print("\n## Mean time per epoch (s)\n")
print(df.groupby("arm")[["timer/train/sampling_time", "timer/train/training_time", "timer/eval/time", "epoch_time"]].mean().round(1).to_markdown())
