"""Do the best adaptation scales depend on episode composition (subjects per benchmark)?"""
import json, pickle, sys
import numpy as np
sys.path.insert(0, "src")
import parsim
from simulate import make_episodes, with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
base = json.load(open(f"{work}/v2_scales.json"))
comps = {"1 subj/bench": dict(subj_range=(1, 2)), "default 1-4": dict(subj_range=(1, 5)),
         "4-8 subj/bench": dict(subj_range=(4, 9))}
grid = {"bench": [1.25, 1.75, 2.25], "pair": [0.6, 0.8, 1.0], "prior_a": [1.4, 1.8, 2.4], "item": [1.0, 1.4, 1.8]}
out = {}
for name, kw in comps.items():
    eps = with_prior(make_episodes("data/v1", n=120, seed=7, **kw), raw)
    P = parsim.Pool(eps)
    s0 = P.score(base)
    row = {"base": round(s0, 5)}
    for k, vals in grid.items():
        row[k] = {v: round(P.score(dict(base, **{k: v})), 5) for v in vals}
    out[name] = row
    P.pool.terminate()
    print(name, json.dumps(row), flush=True)
json.dump(out, open("results/composition_study.json", "w"), indent=1)
