"""Does the tag kernel help? Scan its scale, then re-check the item scale, on development episodes."""
import json, pickle, sys
sys.path.insert(0, "src")
import parsim
import numpy as np
from simulate import with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_real_dev.pkl", "rb")), raw)
P = parsim.Pool(dev)
best = json.load(open(f"{work}/final_scales.json"))
cur = P.score(best)
print("no tags", round(cur, 5), flush=True)
grid = {"tag": [0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0], "item": [1.0, 1.2, 1.4, 1.8], "bench": [1.25, 1.75, 2.25], "tag ": [0.6, 0.9, 1.2, 1.6]}
for k, vals in grid.items():
    k = k.strip()
    res = {v: P.score(dict(best, **{k: v})) for v in vals}
    v = min(res, key=res.get)
    best[k], cur = v, res[v]
    print(k, {a: round(b, 5) for a, b in res.items()}, "->", v, flush=True)
json.dump(best, open(f"{work}/tag_scales.json", "w"))
print("BEST", json.dumps(best), round(cur, 5), flush=True)
