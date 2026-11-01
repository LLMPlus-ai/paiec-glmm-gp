"""Final experiments on validation episodes (never used for tuning).

Writes results/experiments.json with, for every method: Brier ALC (mean over
pairs, averaged over acquisition seeds), its standard error (pairs resampled by
episode), per-budget Brier and ECE.

Usage: python experiments.py <work dir> <scales json> <out json>
"""

import json
import pickle
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, "src")
sys.path.insert(0, "submission")
from simulate import BUDGETS, WEIGHTS, Predictor, make_episodes, run_episode, with_prior  # noqa: E402
sys.path.insert(0, "experimental")
import labeling_uncertainty as labeling  # noqa: E402

SEEDS = (0, 1, 2)


def labeling_policy():
    """Wrap the submitted labeling.acquisition_function for the simulator."""
    def pol(p, ctx):
        c = {"subject_id": "pair%d_%d" % (pol.episode, ctx["pair"]), "benchmark_id": "b",
             "labels_acquired": ctx["labels_acquired"], "labels_remaining": ctx["labels_remaining"],
             "max_labels": 31, "items_remaining": ctx["items_remaining"]}
        return labeling.acquisition_function([{}, {"item_content": str(pol.calls)}], p, [], c)
    pol.episode, pol.calls = 0, 0
    return pol


def run(episodes, make_pred, mode="model", policy="random", pooling=True):
    per_seed, eces = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        B = []
        for ei, ep in enumerate(episodes):
            if callable(policy):
                policy.episode = seed * 100000 + ei
                labeling._HISTORY.clear()
            B.append(run_episode(ep, make_pred(), policy, rng, mode, pooling, eces))
        per_seed.append(B)
    B = np.mean([np.concatenate(b) for b in per_seed], axis=0)          # pairs x budgets
    alc = B @ np.asarray(WEIGHTS)
    ep_id = np.concatenate([[i] * len(b) for i, b in enumerate(per_seed[0])])
    # Episode-level bootstrap SE of the pair-mean ALC.
    rng = np.random.default_rng(123)
    n_ep = len(per_seed[0])
    boots = []
    for _ in range(500):
        pick = rng.integers(0, n_ep, n_ep)
        idx = np.concatenate([np.flatnonzero(ep_id == e) for e in pick])
        boots.append(alc[idx].mean())
    ece = {BUDGETS[b]: float(np.mean([v for k, v in eces if k == b])) for b in range(len(BUDGETS))}
    return {"alc": float(alc.mean()), "se": float(np.std(boots)), "per_budget": B.mean(0).round(5).tolist(),
            "ece": ece, "pair_alc": alc.tolist(), "n_pairs": int(len(alc))}


def population_weights(ybar, a, b):
    """Weights that move the pair success-rate histogram of the episodes towards Beta(a, b)."""
    h, _ = np.histogram(ybar, np.linspace(0, 1, 11), density=True)
    w = stats.beta(a, b).pdf(ybar) / np.maximum(h[np.minimum((ybar * 10).astype(int), 9)], 0.05)
    w = np.minimum(w, np.percentile(w, 99))
    return w / w.sum()


def main(work, scales_path, out_path):
    best = json.load(open(scales_path))
    v1 = json.load(open(f"{work}/final_scales.json"))
    raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
    val = with_prior(pickle.load(open(f"{work}/eps_real_val.pkl", "rb")), raw)
    c0 = float(np.median(np.load(f"{work}/oof_abs.npy")))
    const_prior = with_prior(pickle.load(open(f"{work}/eps_real_val.pkl", "rb")), np.full(len(raw), c0))
    res = {}

    def log(name, r):
        res[name] = r
        print(f"{name:44s} ALC={r['alc']:.4f} \u00b1{r['se']:.4f}  {np.round(r['per_budget'], 4).tolist()}", flush=True)
        json.dump(res, open(out_path, "w"))

    P = lambda **kw: (lambda: Predictor(dict(best, **kw)))
    log("Constant 0.5", run(val, P(), mode="const"))
    log("Empirical mean (official baseline)", run(val, P(), mode="emp_mean"))
    log("Zero-label prior only", run(val, lambda: Predictor(best, adapt=False)))
    log("Previous model (first submission)", run(val, lambda: Predictor(v1)))
    log("GLMM, constant prior", run(const_prior, P()))
    log("GLMM, no item effects", run(val, P(item=1e-3, tag=0.0, pitem=0.0)))
    log("GLMM, independent item effects (rho=0)", run(val, P(rho=0.0, item=0.6, tag=0.0)))
    log("Full without tag kernel", run(val, P(tag=0.0)))
    log("Full without centring", run(val, P(centre_k=-1.0, ell=0.3)))
    log("Full without population offset (prior_b=0)", run(val, P(prior_b=0.0)))
    log("Full model", run(val, P()))
    submitted = json.load(open("submission/artifacts/adapt_config.json"))
    log("Submitted configuration", run(val, lambda: Predictor(submitted)))
    log("Full, no cross-pair pooling", run(val, P(), pooling=False))
    log("Full + uncertainty acquisition (labeling.py)", run(val, P(), policy=labeling_policy()))
    # The same pairs reweighted to a low-success population like the formative runs.
    ybar = np.array([np.clip(p["eval_y"].mean(), 0.005, 0.995) for ep in val for p in ep])
    w = population_weights(ybar, 1.2, 2.8)
    res["reweighted"] = {k: float(np.dot(res[k]["pair_alc"], w)) for k in
                         ("Previous model (first submission)", "Full model", "Submitted configuration")}
    print("reweighted", res["reweighted"], flush=True)
    # Robustness: one acquisition/evaluation split per benchmark (no item overlap).
    kw = dict(subj_range=(1, 3), item_range=(88, 137))
    vb = with_prior(make_episodes(sys.argv[4] if len(sys.argv) > 4 else "data/v1", n=200, seed=2, split="bench", **kw), raw)
    log("[bench split] Empirical mean", run(vb, P(), mode="emp_mean"))
    log("[bench split] Full", run(vb, P()))
    # Robustness: the larger pools of the original simulator setting.
    wide = with_prior(make_episodes(sys.argv[4] if len(sys.argv) > 4 else "data/v1", n=200, seed=2), raw)
    log("[1-4 subjects, 90-360 items] Previous model", run(wide, lambda: Predictor(v1)))
    log("[1-4 subjects, 90-360 items] Full", run(wide, P()))
    log("[1-4 subjects, 90-360 items] Submitted configuration", run(wide, lambda: Predictor(submitted)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
