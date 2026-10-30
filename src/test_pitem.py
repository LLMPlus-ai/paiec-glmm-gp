import json, pickle, sys
import numpy as np
sys.path.insert(0, "src")
from simulate import Predictor, evaluate, with_prior
work = "data/v1/work"
raw = np.load(f"{work}/oof_abs.npy") + np.load(f"{work}/oof_within.npy")
dev = with_prior(pickle.load(open(f"{work}/eps_dev.pkl", "rb")), raw)
best = json.load(open(f"{work}/best_scales.json"))
score = lambda c: np.mean([evaluate(dev, Predictor(c), seed=s)[0] for s in (0, 1)])
print("pitem=0 (should match tune2 start):", round(score(dict(best, pitem=0.0)), 5), flush=True)
for v in (0.3, 0.6, 1.0):
    print("pitem", v, round(score(dict(best, pitem=v)), 5), flush=True)
