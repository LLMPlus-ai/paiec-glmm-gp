"""Stage 2 (final): both LightGBM priors with one CV-chosen number of rounds.

  abs    : P(y) from out-of-fold features (absolute success probability)
  within : same features, init_score = benchmark logit mean (within-benchmark deviation)

For each model, every fold is trained for up to N_MAX rounds while the weighted
validation log-loss on the held-out fold is recorded. The curves are summed over
folds and a single round count n* is chosen, so no fold's own labels pick its
stopping point. Out-of-fold scores are then taken at n*; final models are
trained on all rows with n* rounds and exported for the submission.

Usage: python train_priors.py <data dir> <artifact dir>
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
N_MAX = {"abs": 1500, "within": 600}


def logit_clip(p):
    p = np.clip(p, 0.02, 0.98)
    return np.log(p / (1 - p))


def main(data_dir, art_dir):
    work = os.path.join(data_dir, "work")
    rows = pd.read_parquet(os.path.join(work, "rows.parquet"))
    X = np.load(os.path.join(work, "X_oof.npy")).astype(np.float64)
    y = rows["y"].to_numpy()
    folds = rows["fold"].to_numpy()
    modern = rows["year"].isin(["2025", "2026"]).to_numpy()
    n_pair = rows.groupby(["slug", "skey"])["y"].transform("size").to_numpy()
    pib = rows.groupby("slug")["skey"].transform("nunique").to_numpy()
    w = (1.0 / np.minimum(n_pair, CAP)) / np.sqrt(pib) * np.where(modern, 2.0, 1.0)
    rows["_r"] = np.random.default_rng(0).permutation(len(rows))
    keep = rows.groupby(["slug", "skey"])["_r"].rank(method="first").to_numpy() <= CAP
    init_within = logit_clip(rows["slug"].map(rows.groupby("slug")["y"].mean()).to_numpy())
    summary = {}
    for kind in ("abs", "within"):
        init = init_within if kind == "within" else np.zeros(len(rows))
        curves, boosters = [], []
        for k in sorted(np.unique(folds)):
            tr, va = keep & (folds != k), keep & (folds == k)
            dtr = lgb.Dataset(X[tr], y[tr], weight=w[tr], init_score=init[tr], feature_name=FEATURE_NAMES)
            dva = lgb.Dataset(X[va], y[va], weight=w[va], init_score=init[va], reference=dtr)
            rec = {}
            bst = lgb.train(PARAMS, dtr, num_boost_round=N_MAX[kind], valid_sets=[dva], valid_names=["va"],
                            callbacks=[lgb.record_evaluation(rec)])
            # LightGBM reports the weighted mean loss; convert to a weighted sum per fold.
            curves.append(np.asarray(rec["va"]["binary_logloss"]) * w[va].sum())
            boosters.append(bst)
        total = np.sum(curves, axis=0)
        n_star = int(np.argmin(total)) + 1
        base = None
        oof = np.zeros(len(rows))
        for k, bst in zip(sorted(np.unique(folds)), boosters):
            m = folds == k
            oof[m] = bst.predict(X[m], raw_score=True, num_iteration=n_star)
        per_fold_best = [int(np.argmin(c)) + 1 for c in curves]
        print(f"[{kind}] n*={n_star}  per-fold argmin={per_fold_best}  "
              f"rel. loss at n* vs 1 round: {total[n_star - 1] / total[0]:.4f}", flush=True)
        np.save(os.path.join(work, f"oof_{kind}.npy"), oof)
        dall = lgb.Dataset(X[keep], y[keep], weight=w[keep], init_score=init[keep], feature_name=FEATURE_NAMES)
        final = lgb.train(PARAMS, dall, num_boost_round=n_star)
        path = os.path.join(art_dir, "gbdt.json" if kind == "abs" else "gbdt_within.json")
        export_lightgbm(final, path)
        idx = np.random.default_rng(1).choice(len(rows), 2000, replace=False)
        diff = np.abs(FlatForest(path).raw_score(X[idx]) - final.predict(X[idx], raw_score=True)).max()
        imp = pd.Series(final.feature_importance("gain"), index=FEATURE_NAMES).sort_values(ascending=False)
        imp.to_csv(os.path.join(work, f"importance_{kind}.csv"))
        summary[kind] = {"n_star": n_star, "per_fold_argmin": per_fold_best, "numpy_max_abs_diff": float(diff),
                         "curve_total": total.tolist()}
        print(f"[{kind}] exported {path}; numpy vs lightgbm max |diff| = {diff:.2e}", flush=True)
    json.dump(summary, open(os.path.join(work, "priors_cv.json"), "w"))
    json.dump({"a": 1.0, "b": 0.0}, open(os.path.join(art_dir, "calibration.json"), "w"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
