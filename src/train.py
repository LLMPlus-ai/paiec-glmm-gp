"""Train the zero-label prior with leave-benchmark-out (grouped K-fold) features.

Stages (each cached under <data dir>/work):
  1. Static text embeddings for every training item (paiec_rt.textemb).
  2. For each of K benchmark folds and for 'all': a hierarchical Rasch fit on the
     other folds, a ridge model of item difficulty from text, and an embedding PCA.
  3. Out-of-fold feature matrix: each row only sees abilities / text models fitted
     without its own benchmark, mirroring the held-out-benchmark test.
  4. LightGBM on those features with grouped CV -> out-of-fold priors, then a final
     model on all rows; Platt calibration fitted on out-of-fold raw scores.
  5. Export runtime artifacts into submission/artifacts.

Usage: python train.py <data dir> <artifact dir>
"""

import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
sys.path.insert(0, HERE)
from paiec_rt import features as F  # noqa: E402
from paiec_rt.gbdt import FlatForest, export_lightgbm  # noqa: E402
from paiec_rt.textemb import StaticEmbedder  # noqa: E402
from paiec_rt.zeroshot import ABILITY_NAMES, FEATURE_NAMES, N_PCA, AbilityTable  # noqa: E402
from irt import fit_rasch  # noqa: E402

K_FOLDS = 5
SEED = 20261030
MAX_ROWS_PER_PAIR_GBDT = 400
RASCH_PAIR_CAP = 400.0
RIDGE_L2 = 30.0
SUBJECT_FIELDS = ["normalized_name", "provider", "release_date", "access_date", "harness",
                  "harness_version", "reasoning_effort", "subject_features_extra"]

_EMB = None


def _emb_init(potion_dir):
    global _EMB
    _EMB = StaticEmbedder(potion_dir)


def _emb_one(text):
    return _EMB.embed(text)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(data_dir):
    subj = pd.read_parquet(os.path.join(data_dir, "subjects.parquet"))
    items = pd.read_parquet(os.path.join(data_dir, "items.parquet"))
    resp = pd.read_parquet(os.path.join(data_dir, "responses.parquet"))
    resp = resp[resp["item_id"].isin(set(items["item_id"]))]
    for f in SUBJECT_FIELDS:
        subj[f] = subj[f].fillna("").astype(str)
    subj["skey"] = [F.subject_key(r) for r in subj[SUBJECT_FIELDS].to_dict("records")]
    subj["nkey"] = subj["normalized_name"].map(F.norm)
    subj["ekey"] = [F.model_effort_key(r) for r in subj[SUBJECT_FIELDS].to_dict("records")]
    subj["pkey"] = subj["provider"].map(F.norm)
    return subj, items, resp


def embeddings(items, work, potion_dir):
    path = os.path.join(work, "emb.npy")
    ids_path = os.path.join(work, "emb_ids.json")
    if os.path.exists(path) and json.load(open(ids_path)) == items["item_id"].tolist():
        return np.load(path)
    log("embedding", len(items), "items")
    with Pool(14, initializer=_emb_init, initargs=(potion_dir,)) as pool:
        E = np.stack(pool.map(_emb_one, items["emb_text"].tolist(), chunksize=200))
    np.save(path, E.astype(np.float32))
    json.dump(items["item_id"].tolist(), open(ids_path, "w"))
    return E


def assign_folds(slugs):
    rng = np.random.default_rng(SEED)
    slugs = sorted(slugs)
    perm = rng.permutation(len(slugs))
    return {slugs[i]: int(k % K_FOLDS) for k, i in enumerate(perm)}


def fit_fold(rows, subj, items, E, train_slugs):
    """Rasch + ridge + PCA using only benchmarks in train_slugs."""
    tr = rows[rows["slug"].isin(train_slugs)]
    sub = subj.set_index("subject_id")
    names = pd.Index(sorted(set(tr["nkey"])))
    nes = pd.Index(sorted(set(tr["ekey"])))
    sks = pd.Index(sorted(set(tr["skey"])))
    bms = pd.Index(sorted(set(tr["slug"])))
    its = pd.Index(sorted(set(tr["item_id"])))
    pair_n = tr.groupby(["slug", "skey"])["y"].transform("size").to_numpy()
    w = np.minimum(1.0, RASCH_PAIR_CAP / pair_n)
    fit = fit_rasch(names.get_indexer(tr["nkey"]), nes.get_indexer(tr["ekey"]),
                    sks.get_indexer(tr["skey"]), bms.get_indexer(tr["slug"]),
                    its.get_indexer(tr["item_id"]), tr["y"].to_numpy(), w,
                    (len(names), len(nes), len(sks), len(bms), len(its)))
    tab = lambda idx, th, sd, n: {k: [float(th[i]), float(sd[i]), int(n[i])] for i, k in enumerate(idx)}
    spec = {"name": tab(names, fit["theta_name"], fit["sd_name"], fit["n_name"]),
            "ne": tab(nes, fit["theta_ne"], fit["sd_ne"], fit["n_ne"]),
            "subj": tab(sks, fit["theta_subj"], fit["sd_subj"], fit["n_subj"])}
    # Provider prior: n-weighted mean model ability among that provider's models.
    prov = sub.drop_duplicates("nkey").set_index("nkey")["pkey"]
    acc = {}
    for i, k in enumerate(names):
        p = prov.get(k, "")
        if p:
            a = acc.setdefault(p, [0.0, 0.0])
            wt = math.sqrt(fit["n_name"][i])
            a[0] += wt * fit["theta_name"][i]
            a[1] += wt
    spec["provider"] = {p: a[0] / a[1] for p, a in acc.items() if a[1] > 0}

    # Ridge: item difficulty (benchmark mean + item effect) from text features.
    item_pos = pd.Index(items["item_id"])
    tr_items = item_pos.get_indexer(its)
    diff = fit["mu_bench"][bms.get_indexer(items["slug"].iloc[tr_items])] + fit["b_item"]
    num = np.nan_to_num(items[F.ITEM_NUMERIC_NAMES].to_numpy(np.float64))
    num[:, list(F.ITEM_INTERACTOR_COLS)] = 0.0
    X = np.concatenate([E.astype(np.float64), num], axis=1)
    Xt = X[tr_items]
    # Weight items so each benchmark contributes equally to the text model.
    bslug = items["slug"].iloc[tr_items].to_numpy()
    cnt = pd.Series(bslug).map(pd.Series(bslug).value_counts()).to_numpy()
    wi = 1.0 / cnt
    mu = np.average(Xt, axis=0, weights=wi)
    sd = np.sqrt(np.average((Xt - mu) ** 2, axis=0, weights=wi)) + 1e-6
    Z = (Xt - mu) / sd
    ym = np.average(diff, weights=wi)
    # Each benchmark has total weight 1, so RIDGE_L2 is measured in benchmarks.
    A = (Z * wi[:, None]).T @ Z + RIDGE_L2 * np.eye(Z.shape[1])
    wr = np.linalg.solve(A, (Z * wi[:, None]).T @ (diff - ym))
    # PCA of embeddings (benchmark-balanced) for the GBDT.
    Et = E[tr_items].astype(np.float64)
    pm = np.average(Et, axis=0, weights=wi)
    C = ((Et - pm) * wi[:, None]).T @ (Et - pm) / wi.sum()
    evals, evecs = np.linalg.eigh(C)
    comp = evecs[:, ::-1][:, :N_PCA].T
    text = {"ridge_w": wr, "ridge_b": ym, "ridge_mu": mu, "ridge_sd": sd,
            "pca_mean": pm, "pca_comp": comp}
    return spec, text, fit


def item_block(items, E, text):
    num = items[F.ITEM_NUMERIC_NAMES].to_numpy(np.float64)
    content = np.nan_to_num(num.copy())
    content[:, list(F.ITEM_INTERACTOR_COLS)] = 0.0
    X = np.concatenate([E.astype(np.float64), content], axis=1)
    diff = ((X - text["ridge_mu"]) / text["ridge_sd"]) @ text["ridge_w"] + text["ridge_b"]
    pcs = (E.astype(np.float64) - text["pca_mean"]) @ text["pca_comp"].T
    return num, diff, pcs


def subject_block(subj, spec):
    tab = AbilityTable(spec)
    recs = subj[SUBJECT_FIELDS].to_dict("records")
    s_num = np.array([F.subject_numeric(r) for r in recs], dtype=np.float64)
    ab = np.array([tab.features(r) for r in recs], dtype=np.float64)
    return s_num, ab


def build_matrix(rows, subj, items, E, spec, text):
    """Feature matrix for the given response rows (same layout as ZeroShot)."""
    s_num, ab = subject_block(subj, spec)
    si = pd.Index(subj["subject_id"]).get_indexer(rows["subject_id"])
    ii = pd.Index(items["item_id"]).get_indexer(rows["item_id"])
    num, diff, pcs = item_block(items, E, text)
    inum = num[ii].copy()
    inter = rows["interactors"].fillna("").astype(str).to_numpy()
    inum[:, F.ITEM_INTERACTOR_COLS[0]] = (pd.Series(inter).str.len() > 0).to_numpy(np.float64)
    inum[:, F.ITEM_INTERACTOR_COLS[1]] = np.log1p(pd.Series(inter).str.len().to_numpy(np.float64))
    total = ab[si, ABILITY_NAMES.index("a_th_total")]
    irt = total - diff[ii]
    X = np.concatenate([s_num[si], ab[si], inum, diff[ii][:, None], irt[:, None], pcs[ii]], axis=1)
    assert X.shape[1] == len(FEATURE_NAMES)
    return X


def main(data_dir, art_dir):
    work = os.path.join(data_dir, "work")
    os.makedirs(work, exist_ok=True)
    os.makedirs(art_dir, exist_ok=True)
    subj, items, resp = load(data_dir)
    log("rows", len(resp), "items", len(items), "subjects", len(subj), "benchmarks", resp["slug"].nunique())
    E = embeddings(items, work, os.path.join(art_dir, "potion"))
    s = subj.set_index("subject_id")
    rows = resp.copy()
    for c in ("skey", "nkey", "ekey"):
        rows[c] = s[c].reindex(rows["subject_id"]).to_numpy()
    rows["year"] = s["release_date"].reindex(rows["subject_id"]).str[:4].to_numpy()
    folds = assign_folds(rows["slug"].unique())
    rows["fold"] = rows["slug"].map(folds).astype(int)
    json.dump(folds, open(os.path.join(work, "folds.json"), "w"), indent=1)

    # Out-of-fold features.
    X = np.full((len(rows), len(FEATURE_NAMES)), np.nan)
    fold_text = {}
    for k in range(K_FOLDS):
        t0 = time.time()
        train_slugs = set(rows.loc[rows["fold"] != k, "slug"])
        spec, text, fit = fit_fold(rows, subj, items, E, train_slugs)
        fold_text[k] = (spec, text)
        m = (rows["fold"] == k).to_numpy()
        X[m] = build_matrix(rows[m], subj, items, E, spec, text)
        log(f"fold {k}: rasch converged={fit['converged']} names={len(spec['name'])} "
            f"held-out rows={m.sum()} ({time.time() - t0:.0f}s)")
    np.save(os.path.join(work, "X_oof.npy"), X.astype(np.float32))
    rows.reset_index(drop=True).to_parquet(os.path.join(work, "rows.parquet"))

    # Final abilities / text models on all benchmarks for the submission.
    spec, text, fit = fit_fold(rows, subj, items, E, set(rows["slug"]))
    json.dump(spec, open(os.path.join(art_dir, "abilities.json"), "w"))
    np.savez(os.path.join(art_dir, "text_models.npz"), **text)
    log("final rasch converged", fit["converged"], "names", len(spec["name"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
