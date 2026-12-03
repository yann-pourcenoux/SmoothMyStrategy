"""Summarise rl_metrics.csv (written by read_wandb.py)."""
import pandas as pd

d = pd.read_csv("docs/research/empirical/rl_metrics.csv")
for tag, g in d.groupby("tag"):
    print(f"\n## {tag}: per-epoch eval/reward (rows=epoch, cols=seed)\n")
    print(g.pivot(index="epoch", columns="seed", values="eval/reward").to_markdown(floatfmt=".3f"))
    print(f"\n## {tag}: per-epoch eval/sharpe_ratio\n")
    print(g.pivot(index="epoch", columns="seed", values="eval/sharpe_ratio").to_markdown(floatfmt=".2f"))
    print(f"\n## {tag}: per-epoch train/alpha\n")
    print(g.pivot(index="epoch", columns="seed", values="train/alpha").to_markdown(floatfmt=".2e"))
    last = g[g.epoch == g.epoch.max()].set_index("seed")
    best = g.loc[g.groupby("seed")["eval/reward"].idxmax()].set_index("seed")
    s = pd.DataFrame({
        "final reward": last["eval/reward"], "best reward": best["eval/reward"], "best epoch": best["epoch"],
        "final sharpe": last["eval/sharpe_ratio"], "sharpe@best": best["eval/sharpe_ratio"],
    })
    print(f"\n## {tag}: across seeds (final epoch = {g.epoch.max()})\n")
    print(s.to_markdown(floatfmt=".3f"))
    print(s.agg(["mean", "std", "min", "max"]).to_markdown(floatfmt=".3f"))
