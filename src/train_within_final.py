"""Final within-benchmark LightGBM (init_score = benchmark logit mean) on all rows.

Usage: python train_within_final.py <data dir> <artifact dir>
"""
import json, os, sys
import lightgbm as lgb
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
sys.path.insert(0, HERE)
from paiec_rt.gbdt import FlatForest, export_lightgbm
from paiec_rt.zeroshot import FEATURE_NAMES
from train_gbdt import PARAMS, CAP

data_dir, art_dir = sys.argv[1], sys.argv[2]
work = os.path.join(data_dir, "work")
rows = pd.read_parquet(os.path.join(work, "rows.parquet"))
X = np.load(os.path.join(work, "X_oof.npy")).astype(np.float64)
y = rows["y"].to_numpy()
L = lambda p: np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))
init = L(rows["slug"].map(rows.groupby("slug")["y"].mean()).to_numpy())
modern = rows["year"].isin(["2025", "2026"]).to_numpy()
n_pair = rows.groupby(["slug", "skey"])["y"].transform("size").to_numpy()
pib = rows.groupby("slug")["skey"].transform("nunique").to_numpy()
w = (1.0 / np.minimum(n_pair, CAP)) / np.sqrt(pib) * np.where(modern, 2.0, 1.0)
rows["_r"] = np.random.default_rng(0).permutation(len(rows))
keep = rows.groupby(["slug", "skey"])["_r"].rank(method="first").to_numpy() <= CAP
best = json.load(open(os.path.join(work, "prior_variants.json")))["within_best_iter"]
n = int(np.mean(best) * 1.1)
bst = lgb.train(PARAMS, lgb.Dataset(X[keep], y[keep], weight=w[keep], init_score=init[keep],
                                    feature_name=FEATURE_NAMES), num_boost_round=n)
export_lightgbm(bst, os.path.join(art_dir, "gbdt_within.json"))
ff = FlatForest(os.path.join(art_dir, "gbdt_within.json"))
idx = np.random.default_rng(1).choice(len(rows), 2000, replace=False)
print("rounds", n, "numpy vs lightgbm max diff", np.abs(ff.raw_score(X[idx]) - bst.predict(X[idx], raw_score=True)).max())
imp = pd.Series(bst.feature_importance("gain"), index=FEATURE_NAMES).sort_values(ascending=False)
imp.to_csv(os.path.join(work, "within_importance.csv")); print(imp.head(15).to_string())
