"""Can the simulator reproduce platform differences once its population matches the platform's?

Platform runs on seven benchmarks: first-model scales about 0.157-0.159, v2 scales with offset 0
about 0.21, with +0.4 about 0.22, with -1.0 about 0.19; budget 1 is 0.176 against 0.234.
Pair success rates are weighted towards Beta(a, b) with a saturated low-success shape.
"""
import json, pickle, sys
sys.path.insert(0, "src")
import parsim
import numpy as np
from scipy import stats
from simulate import WEIGHTS, with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
W = np.asarray(WEIGHTS)
dev = with_prior(pickle.load(open(f"{work}/eps_real_dev.pkl", "rb")), raw)
ybar = np.array([np.clip(p["eval_y"].mean(), 0.005, 0.995) for ep in dev for p in ep])
print("sim pair mean-y deciles", np.percentile(ybar, np.arange(10, 100, 10)).round(2), "mean y(1-y)", round(np.mean(ybar * (1 - ybar)), 3))


def weights(a, b):
    h, _ = np.histogram(ybar, np.linspace(0, 1, 11), density=True)
    w = stats.beta(a, b).pdf(ybar) / np.maximum(h[np.minimum((ybar * 10).astype(int), 9)], 0.05)
    w = np.minimum(w, np.percentile(w, 99))
    print(f"Beta({a},{b}) ESS", round(w.sum() ** 2 / (w ** 2).sum()), "mean y", round(np.average(ybar, weights=w), 3), "mean y(1-y)", round(np.average(ybar * (1 - ybar), weights=w), 3), flush=True)
    return w / w.sum()


P = parsim.Pool(dev)
v1 = json.load(open(f"{work}/final_scales.json"))
v2 = json.load(open(f"{work}/v2_scales.json"))
configs = {"v1": v1, "v2 b+.4": v2, "v2 b0": dict(v2, prior_b=0.0), "v2 b-1": dict(v2, prior_b=-1.0),
           "v2 no centre": dict(v2, centre_k=-1.0, ell=0.3, prior_b=0.0), "v2 no tag": dict(v2, tag=0.0, prior_b=0.0),
           "v2 var1": dict(v2, var_scale=1.0, prior_b=0.0), "v2 a2.4": dict(v2, prior_a=2.4, prior_b=0.0),
           "v1 a1.8": dict(v1, prior_a=1.8), "v1 b-1": dict(v1, prior_b=-1.0), "v1 tag": dict(v1, tag=0.9),
           "v1 bench2.5": dict(v1, bench=2.5), "v1 pair1.2": dict(v1, pair=1.2), "v1 var1.3": dict(v1, var_scale=1.3),
           "v1 var.7": dict(v1, var_scale=0.7), "v1 a1.8 b-.5": dict(v1, prior_a=1.8, prior_b=-0.5)}
B = {k: np.mean(P.briers(c), axis=0) for k, c in configs.items()}
for ab in ((1.2, 2.8), (0.5, 1.2), (0.35, 0.9)):
    w = weights(*ab)
    for k, b in B.items():
        print(f"  {k:14s} ALC {(b @ W) @ w:.4f}  budgets {np.round(w @ b, 3).tolist()}", flush=True)
