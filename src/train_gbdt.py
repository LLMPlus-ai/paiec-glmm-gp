"""Stage 2: LightGBM prior on out-of-fold features, grouped by benchmark fold.

Reports zero-label Brier averaged equally over test-like subject-benchmark
pairs (2025-2026 subjects, >= 80 distinct items), the competition's weighting,
for several reference predictors. Exports the final model + calibration.

Usage: python train_gbdt.py <data dir> <artifact dir> [n_rounds]
"""

import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
from paiec_rt.gbdt import FlatForest, export_lightgbm  # noqa: E402
from paiec_rt.zeroshot import FEATURE_NAMES  # noqa: E402

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=400,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0,
              max_bin=255, verbose=-1, seed=7, num_threads=16)
CAP = 400


def sig(z):
    return 1 / (1 + np.exp(-z))


def pair_brier(rows, p, mask):
    d = rows.loc[mask, ["slug", "skey"]].copy()
    d["se"] = (p[mask] - rows.loc[mask, "y"].to_numpy()) ** 2
    return d.groupby(["slug", "skey"])["se"].mean().mean()


def main(data_dir, art_dir, n_rounds=None):
    work = os.path.join(data_dir, "work")
    rows = pd.read_parquet(os.path.join(work, "rows.parquet"))
    X = np.load(os.path.join(work, "X_oof.npy")).astype(np.float64)
    y = rows["y"].to_numpy()
    g = rows.groupby(["slug", "skey"])
    n_pair = g["y"].transform("size").to_numpy()
    n_items_pair = g["item_id"].transform("nunique").to_numpy()
    pairs_in_bench = rows.groupby("slug")["skey"].transform("nunique").to_numpy()
    modern = rows["year"].isin(["2025", "2026"]).to_numpy()
    # Equal weight per pair, damped for benchmarks with many pairs, 2025-26 upweighted.
    w = (1.0 / np.minimum(n_pair, CAP)) / np.sqrt(pairs_in_bench) * np.where(modern, 2.0, 1.0)
    # Keep a random subset of at most CAP rows per pair for speed and balance.
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows))
    rank = np.empty(len(rows), dtype=np.int64)
    rank[order] = np.arange(len(rows))
    rows["_r"] = rank
    keep = (rows.groupby(["slug", "skey"])["_r"].rank(method="first").to_numpy() <= CAP)
    test_like = modern & (n_items_pair >= 80)
    print("rows", len(rows), "kept for gbdt", keep.sum(), "test-like rows", test_like.sum(),
          "test-like pairs", rows.loc[test_like].groupby(["slug", "skey"]).ngroups,
          "benchmarks", rows.loc[test_like, "slug"].nunique(), flush=True)

    folds = rows["fold"].to_numpy()
    oof = np.zeros(len(rows))
    best = []
    for k in sorted(np.unique(folds)):
        tr = keep & (folds != k)
        va = keep & (folds == k)
        dtr = lgb.Dataset(X[tr], y[tr], weight=w[tr], feature_name=FEATURE_NAMES, free_raw_data=False)
        dva = lgb.Dataset(X[va], y[va], weight=w[va], reference=dtr)
        bst = lgb.train(PARAMS, dtr, num_boost_round=n_rounds or 2000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)] if not n_rounds else [])
        best.append(bst.best_iteration or n_rounds)
        oof[folds == k] = bst.predict(X[folds == k], raw_score=True,
                                      num_iteration=bst.best_iteration or None)
        print(f"fold {k}: best_iter={best[-1]}", flush=True)

    # Platt calibration of out-of-fold raw scores (weighted like training).
    from scipy.optimize import minimize

    def nll(ab):
        z = ab[0] * oof[keep] + ab[1]
        return np.sum(w[keep] * (np.logaddexp(0, z) - y[keep] * z))
    cal = minimize(nll, [1.0, 0.0], method="Nelder-Mead").x
    p_raw, p_cal = sig(oof), sig(cal[0] * oof + cal[1])
    irt = X[:, FEATURE_NAMES.index("x_irt_logit")]
    p_irt = np.where(np.isnan(irt), 0.5, sig(np.nan_to_num(irt)))
    bench_mean_oracle = rows.groupby("slug")["y"].transform("mean").to_numpy()
    pair_mean_oracle = rows.groupby(["slug", "skey"])["y"].transform("mean").to_numpy()
    print("calibration a,b =", cal)
    for name, p in [("const 0.5", np.full(len(rows), 0.5)), ("IRT logit only", p_irt),
                    ("GBDT raw", p_raw), ("GBDT calibrated", p_cal),
                    ("oracle benchmark mean", bench_mean_oracle), ("oracle pair mean", pair_mean_oracle)]:
        print(f"  {name:24s} test-like pair Brier = {pair_brier(rows, p, test_like):.4f}   "
              f"all-pairs Brier = {pair_brier(rows, p, np.ones(len(rows), bool)):.4f}")
    np.save(os.path.join(work, "oof_raw.npy"), oof)
    json.dump({"a": float(cal[0]), "b": float(cal[1]), "best_iter": best},
              open(os.path.join(work, "gbdt_cv.json"), "w"))

    # Final model on all kept rows.
    n_final = int(np.mean(best) * 1.1)
    dall = lgb.Dataset(X[keep], y[keep], weight=w[keep], feature_name=FEATURE_NAMES)
    bst = lgb.train(PARAMS, dall, num_boost_round=n_final)
    export_lightgbm(bst, os.path.join(art_dir, "gbdt.json"))
    json.dump({"a": float(cal[0]), "b": float(cal[1])}, open(os.path.join(art_dir, "calibration.json"), "w"))
    imp = pd.Series(bst.feature_importance("gain"), index=FEATURE_NAMES).sort_values(ascending=False)
    imp.to_csv(os.path.join(work, "gbdt_importance.csv"))
    print(imp.head(25).to_string())
    ff = FlatForest(os.path.join(art_dir, "gbdt.json"))
    idx = np.random.default_rng(1).choice(len(rows), 2000, replace=False)
    diff = np.abs(ff.raw_score(X[idx]) - bst.predict(X[idx], raw_score=True)).max()
    print("numpy forest max |diff| vs lightgbm:", diff)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
