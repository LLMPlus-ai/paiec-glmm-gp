"""Coordinate search of GLMM scales on dev episodes; report on validation episodes."""
import json, pickle, sys, time
import numpy as np
sys.path.insert(0, "src")
from simulate import Predictor, evaluate, with_prior

work = sys.argv[1]
raw = np.load(f"{work}/oof_raw.npy") + np.load(f"{work}/prior_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_dev.pkl", "rb")), raw)
val = with_prior(pickle.load(open(f"{work}/eps_val.pkl", "rb")), raw)
best = {"bench": 1.5, "pair": 0.8, "subject": 0.15, "item": 1.0, "rho": 0.95, "ell": 0.3, "prior_a": 1.2, "prior_b": 0.0}
grid = {"bench": [1.0, 1.25, 1.5, 1.75, 2.0], "pair": [0.5, 0.65, 0.8, 0.95, 1.1],
        "item": [0.6, 0.8, 1.0, 1.2, 1.4], "rho": [0.8, 0.9, 0.95, 0.99], "ell": [0.15, 0.3, 0.6, 1.2],
        "prior_a": [0.9, 1.0, 1.2, 1.4], "subject": [0.05, 0.15, 0.3]}
score = lambda c: evaluate(dev, Predictor(c))[0]
cur = score(best)
print("start", round(cur, 5), flush=True)
for rnd in range(2):
    for k, vals in grid.items():
        res = {v: score(dict(best, **{k: v})) for v in vals}
        v = min(res, key=res.get)
        best[k], cur = v, res[v]
        print(rnd, k, {a: round(b, 5) for a, b in res.items()}, "->", v, flush=True)
a, B, _ = evaluate(val, Predictor(best))
print("BEST", json.dumps(best), "dev", round(cur, 5), "val", round(a, 5), np.round(B, 4).tolist(), flush=True)
json.dump(best, open(f"{work}/best_scales.json", "w"))
