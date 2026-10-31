"""Pair-level population check: how often does the simulator produce the extreme pairs seen on the platform?"""
import json, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from simulate import load_sim_data

pairs, by_pair, E = load_sim_data("data/v1")
rows = []
for (b, s), df in by_pair.items():
    g = df.groupby("item_id")["y"].mean()
    rows.append(dict(bench=b, subj=s, n=len(g), mean=df["y"].mean(), n_trials=len(df)))
d = pd.DataFrame(rows)
d["bayes_brier"] = d["mean"] * (1 - d["mean"])
print("pairs", len(d), "benches", d.bench.nunique())
print("pair mean y pct", np.percentile(d["mean"], [5, 10, 25, 50, 75, 90, 95]).round(3))
print("share pair var<.1", (d.bayes_brier < .1).mean())
b = d.groupby("bench").agg(n=("subj", "size"), mean=("mean", "mean"), bb=("bayes_brier", "mean"), items=("n", "median"))
print("bench-uniform: share bb<.1", (b.bb < .1).mean(), "bench-mean pct", np.percentile(b["mean"], [5, 10, 25, 50, 75, 90, 95]).round(3))
print(b.n.describe().round(1).to_dict())
print(b["items"].describe().round(0).to_dict())
d.to_parquet("data/v1/work/pair_stats.parquet")
