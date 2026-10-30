"""Out-of-fold alternative priors for the simulator.

  base_rate : ridge regression of logit(benchmark mean) on item text features
              (embedding + numeric), items weighted so each benchmark counts once.
  within    : LightGBM with init_score = logit(benchmark mean), so trees only model
              within-benchmark deviations (subject ability x item structure).
  split     : base_rate + within.

Usage: python prior_variants.py <data dir>
"""

import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
from paiec_rt.zeroshot import FEATURE_NAMES  # noqa: E402
from train_gbdt import PARAMS, CAP  # noqa: E402

L = lambda p: np.log(np.clip(p, 0.02, 0.98) / (1 - np.clip(p, 0.02, 0.98)))


def main(data_dir, ridge_l2=30.0):
    work = os.path.join(data_dir, "work")
    rows = pd.read_parquet(os.path.join(work, "rows.parquet"))
    X = np.load(os.path.join(work, "X_oof.npy")).astype(np.float64)
    items = pd.read_parquet(os.path.join(data_dir, "items.parquet"))
    E = np.load(os.path.join(work, "emb.npy")).astype(np.float64)
    y = rows["y"].to_numpy()
    folds = rows["fold"].to_numpy()
    modern = rows["year"].isin(["2025", "2026"]).to_numpy()
    # Benchmark offset on the logit scale (modern subjects drive the target).
    bmean = rows.groupby("slug")["y"].mean()
    rows["boff"] = L(rows["slug"].map(bmean).to_numpy())

    # --- base-rate ridge from item text, OOF by fold
    num_names = [n for n in FEATURE_NAMES if n.startswith("i_") and n != "i_pred_diff"]
    it = items.set_index("item_id")
    feat = np.concatenate([E, np.nan_to_num(it[[c for c in num_names if c in it.columns]].to_numpy(np.float64))], axis=1)
    ipos = pd.Index(items["item_id"])
    islug = items["slug"].to_numpy()
    ifold = pd.Series(islug).map(dict(zip(rows["slug"], rows["fold"]))).to_numpy()
    itarget = L(pd.Series(islug).map(bmean).to_numpy())
    has = ~pd.isna(ifold)
    base_item = np.full(len(items), np.nan)
    for k in np.unique(folds):
        tr = has & (ifold != k)
        cnt = pd.Series(islug[tr]).map(pd.Series(islug[tr]).value_counts()).to_numpy()
        w = 1.0 / cnt
        Xt = feat[tr]
        mu = np.average(Xt, axis=0, weights=w)
        sd = np.sqrt(np.average((Xt - mu) ** 2, axis=0, weights=w)) + 1e-6
        Z = (Xt - mu) / sd
        ym = np.average(itarget[tr], weights=w)
        coef = np.linalg.solve((Z * w[:, None]).T @ Z + ridge_l2 * np.eye(Z.shape[1]),
                               (Z * w[:, None]).T @ (itarget[tr] - ym))
        te = has & (ifold == k)
        base_item[te] = ((feat[te] - mu) / sd) @ coef + ym
    base_row = base_item[ipos.get_indexer(rows["item_id"])]
    bb = pd.DataFrame({"slug": islug[has], "pred": base_item[has], "true": itarget[has]}).groupby("slug").mean()
    print("base-rate ridge: corr(bench mean pred, true) =", np.corrcoef(bb.pred, bb.true)[0, 1].round(3),
          " rmse =", np.sqrt(((bb.pred - bb.true) ** 2).mean()).round(3), " sd(true) =", bb.true.std().round(3))

    # --- within-benchmark GBDT with benchmark offset as init_score
    g = rows.groupby(["slug", "skey"])
    n_pair = g["y"].transform("size").to_numpy()
    pairs_in_bench = rows.groupby("slug")["skey"].transform("nunique").to_numpy()
    w = (1.0 / np.minimum(n_pair, CAP)) / np.sqrt(pairs_in_bench) * np.where(modern, 2.0, 1.0)
    rng = np.random.default_rng(0)
    rows["_r"] = rng.permutation(len(rows))
    keep = rows.groupby(["slug", "skey"])["_r"].rank(method="first").to_numpy() <= CAP
    init = rows["boff"].to_numpy()
    within = np.zeros(len(rows))
    best = []
    for k in np.unique(folds):
        tr, va = keep & (folds != k), keep & (folds == k)
        dtr = lgb.Dataset(X[tr], y[tr], weight=w[tr], init_score=init[tr], feature_name=FEATURE_NAMES)
        dva = lgb.Dataset(X[va], y[va], weight=w[va], init_score=init[va], reference=dtr)
        bst = lgb.train(PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        best.append(bst.best_iteration)
        within[folds == k] = bst.predict(X[folds == k], raw_score=True, num_iteration=bst.best_iteration)
        print("within fold", k, "best_iter", bst.best_iteration, flush=True)
    np.save(os.path.join(work, "prior_base.npy"), base_row)
    np.save(os.path.join(work, "prior_within.npy"), within)
    json.dump({"within_best_iter": best}, open(os.path.join(work, "prior_variants.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1])
