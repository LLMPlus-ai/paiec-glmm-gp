"""Re-tune GLMM scales with the honest (fixed-round) priors, then the ablation table on validation episodes."""
import json, pickle, sys
import numpy as np
sys.path.insert(0, "src")
from simulate import Predictor, evaluate, with_prior

work = sys.argv[1]
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_dev.pkl", "rb")), raw)
val = with_prior(pickle.load(open(f"{work}/eps_val.pkl", "rb")), raw)
best = json.load(open(f"{work}/best_scales.json"))
grid = {"prior_a": [1.0, 1.4, 1.8, 2.4], "item": [1.2, 1.4, 1.7, 2.0], "rho": [0.95, 0.99, 1.0],
        "ell": [0.2, 0.3, 0.45], "bench": [1.25, 1.5, 1.75], "pair": [0.65, 0.8, 0.95]}
score = lambda c: np.mean([evaluate(dev, Predictor(c), seed=s)[0] for s in (0, 1)])
cur = score(best)
print("start", round(cur, 5), json.dumps(best), flush=True)
for k, vals in grid.items():
    res = {v: score(dict(best, **{k: v})) for v in vals}
    v = min(res, key=res.get)
    best[k], cur = v, res[v]
    print(k, {a: round(b, 5) for a, b in res.items()}, "->", v, flush=True)
json.dump(best, open(f"{work}/best_scales2.json", "w"))
print("BEST", json.dumps(best), "dev", round(cur, 5), flush=True)
