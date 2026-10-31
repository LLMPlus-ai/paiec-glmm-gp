"""Per-budget calibration slope and intercept of the current predictor on development episodes."""
import json, pickle, sys
sys.path.insert(0, "src")
import numpy as np
from scipy.optimize import minimize
from simulate import BUDGETS, Predictor, with_prior

work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_real_dev.pkl", "rb")), raw)[:80]
sc = json.load(open(f"{work}/tag_scales.json"))
rng = np.random.default_rng(0)
Z = {n: ([], []) for n in BUDGETS}
for ep in dev:
    labeled, cur, acq = [], [0] * len(ep), [0] * len(ep)
    pred = Predictor(sc)
    for n in BUDGETS:
        for pi, pr in enumerate(ep):
            st = pr["stream"]
            while acq[pi] < n and cur[pi] < len(st):
                ik, e, r, y = st[cur[pi]]
                if rng.random() < min(1.0, (31 - acq[pi]) / (len(st) - cur[pi])):
                    labeled.append((pr["subj"], pr["bench"], ik, e, r, int(y))); acq[pi] += 1
                cur[pi] += 1
        pred.fit(labeled)
        for pr in ep:
            ps = np.array([pred.predict(pr["subj"], pr["bench"], ik, pr["eval_emb"][t], r) for t, (ik, r) in enumerate(zip(pr["eval_ikey"], pr["eval_raw"]))])
            Z[n][0].append(ps); Z[n][1].append(pr["eval_y"])
for n in BUDGETS:
    p = np.clip(np.concatenate(Z[n][0]), 1e-4, 1 - 1e-4); y = np.concatenate(Z[n][1]).astype(float)
    l = np.log(p / (1 - p))
    def f(t):
        q = 1 / (1 + np.exp(-(t[0] * l + t[1])))
        return np.mean((q - y) ** 2)
    r = minimize(f, [1.0, 0.0], method="Nelder-Mead")
    print(n, "brier", round(np.mean((p - y) ** 2), 5), "recal", round(r.fun, 5), "slope", round(r.x[0], 3), "icpt", round(r.x[1], 3), flush=True)
