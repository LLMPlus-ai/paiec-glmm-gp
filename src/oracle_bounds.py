"""How far can adaptation go? Oracle Brier levels on platform-composition episodes, and cross-benchmark item overlap."""
import json, pickle, sys
sys.path.insert(0, "src")
import numpy as np, pandas as pd

work = "data/v1/work"
eps = pickle.load(open(f"{work}/eps_real_dev.pkl", "rb"))
base, item_or = [], []
for ep in eps:
    for p in ep:
        y = p["eval_y"].astype(float); m = y.mean()
        base.append(np.mean((m - y) ** 2))
print("oracle pair base rate Brier", round(np.mean(base), 4))

rows = pd.read_parquet(f"{work}/rows.parquet", columns=["slug", "skey", "item_id", "y", "year"])
modern = rows[rows.year.isin(["2025", "2026"])]
im = modern.groupby(["slug", "item_id"])["y"].mean().rename("im").reset_index()
pm = modern.groupby(["slug", "skey"])["y"].agg(["mean", "size"]).reset_index()
m = modern.merge(im, on=["slug", "item_id"])
m["e"] = (m.y - m.im) ** 2
print("oracle item mean over modern subjects (leaky upper bound) Brier, bench-avg", round(m.groupby("slug")["e"].mean().mean(), 4))

items = pd.read_parquet("data/v1/items.parquet", columns=["item_id", "slug", "content_crc"])
cnt = items.groupby("content_crc")["slug"].nunique().rename("nb")
items = items.join(cnt, on="content_crc")
s = items.groupby("slug")["nb"].apply(lambda x: (x > 1).mean()).sort_values(ascending=False)
print("items whose exact text appears in another benchmark: overall", round((items.nb > 1).mean(), 4))
print("share of benchmarks with >20% overlap", round((s > .2).mean(), 3), "n", len(s))
slugs = pd.read_parquet(f"{work}/rows.parquet", columns=["slug", "n_items_pair"] if False else ["slug"]).slug.unique()
print(s.head(25).round(2).to_dict())
