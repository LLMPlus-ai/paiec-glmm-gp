"""Final coordinate search with tags and centring on, then a paired comparison on untouched validation episodes."""
import json, pickle, sys
sys.path.insert(0, "src")
import parsim
import numpy as np
from simulate import WEIGHTS, with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_real_dev.pkl", "rb")), raw)
P = parsim.Pool(dev)
best = json.load(open(f"{work}/centre_scales.json"))
grid = {"prior_b": [0.0, 0.1, 0.2, 0.3, 0.4], "prior_a": [1.8, 2.4, 3.0, 3.6], "var_scale": [0.5, 0.7, 1.0, 1.3],
        "bench": [1.5, 1.75, 2.0, 2.25], "pair": [0.6, 0.8, 1.0], "item": [1.2, 1.4, 1.6, 1.8],
        "tag": [0.6, 0.9, 1.2], "ell": [0.6, 0.8, 1.0], "rho": [0.95, 0.99], "centre_k": [0.5, 1.0, 2.0]}
for rnd in range(2):
    for k, vals in grid.items():
        res = {v: P.score(dict(best, **{k: v})) for v in vals}
        v = min(res, key=res.get)
        best[k] = v
        print(rnd, k, {a: round(b, 5) for a, b in res.items()}, "->", v, flush=True)
json.dump(best, open(f"{work}/v2_scales.json", "w"), indent=1)
print("BEST", json.dumps(best), round(res[v], 5), flush=True)
P.pool.terminate()

old = json.load(open(f"{work}/final_scales.json"))
w = np.asarray(WEIGHTS)
for name, f in (("eps_real_val", "eps_real_val.pkl"),):
    val = with_prior(pickle.load(open(f"{work}/{f}", "rb")), raw)
    V = parsim.Pool(val)
    seeds = (10, 11, 12)
    A, B = V.briers(old, seeds), V.briers(best, seeds)
    a, b = np.mean(A, axis=0), np.mean(B, axis=0)
    d = (a - b) @ w
    ep = np.concatenate([[i] * len(e) for i, e in enumerate(val)])
    means = np.array([d[ep == i].mean() for i in range(len(val))])
    print(name, "v1", round((a @ w).mean(), 5), a.mean(0).round(4).tolist())
    print(name, "v2", round((b @ w).mean(), 5), b.mean(0).round(4).tolist())
    print(name, "improvement", round(d.mean(), 5), "paired SE by episode", round(means.std() / np.sqrt(len(means)), 5), flush=True)
