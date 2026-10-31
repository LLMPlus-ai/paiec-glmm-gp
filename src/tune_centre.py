"""Centring from revealed items only: scan the shrinkage, length scale and item scale on development episodes."""
import json, pickle, sys
sys.path.insert(0, "src")
import parsim
import numpy as np
from simulate import with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_real_dev.pkl", "rb")), raw)
P = parsim.Pool(dev)
base = json.load(open(f"{work}/tag_scales.json"))
print("uncentred", round(P.score(base), 5), flush=True)
res = {}
for k in (0.0, 1.0, 3.0, 8.0):
    for ell in (0.3, 0.5, 0.8, 1.2):
        for it in (1.0, 1.4, 1.8):
            res[(k, ell, it)] = P.score(dict(base, centre_k=k, ell=ell, item=it))
    print("k", k, {ell: round(min(v for (a, b, c), v in res.items() if a == k and b == ell), 5) for ell in (0.3, 0.5, 0.8, 1.2)}, flush=True)
k, ell, it = min(res, key=res.get)
best = dict(base, centre_k=k, ell=ell, item=it)
print("BEST", best, round(res[(k, ell, it)], 5), flush=True)
json.dump(best, open(f"{work}/centre_scales.json", "w"))
