"""Compact view of predictability.csv."""
import pandas as pd

import sys
r = pd.read_csv("docs/research/empirical/" + (sys.argv[1] if len(sys.argv) > 1 else "predictability.csv"))
order = list(dict.fromkeys(r.feature))
r["p"] = r.period.str[:2]
cols = ["IC_mean", "IC_std", "ICIR_ann", "t_nonoverlap", "TS_pooled_corr", "TS_corr_meanETF", "TS_frac_pos", "TS_slope_bp_per_sd"]
for h in (1, 5, 21):
    t = r[r.h == h].pivot(index="feature", columns="p", values=cols).reindex(order)
    t = t[[(c, p) for c in cols for p in ["tr", "te"]]]
    t.columns = [f"{c}_{p}" for c, p in t.columns]
    print(f"\n### h={h}\n")
    print(t.to_markdown(floatfmt=".3f"))
