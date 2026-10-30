"""Re-run the no-pooling ablation (and the full model as a check) with the fixed posterior cache."""
import json, pickle, sys
import numpy as np
sys.path.insert(0, "src")
import experiments as X
from simulate import Predictor, with_prior
work, scales, out = sys.argv[1], sys.argv[2], sys.argv[3]
best = json.load(open(scales))
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
val = with_prior(pickle.load(open(f"{work}/eps_val.pkl", "rb")), raw)
res = json.load(open(out))
for name, kw in [("GLMM + GP item effects (full)", {}), ("Full, no cross-pair pooling", {"pooling": False})]:
    r = X.run(val, lambda: Predictor(best), **kw)
    print(f"{name:40s} ALC={r['alc']:.4f} ±{r['se']:.4f} {np.round(r['per_budget'], 4).tolist()}", flush=True)
    res[name] = r
    json.dump(res, open(out, "w"))
