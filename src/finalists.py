"""Simulated validation of the configurations compared head to head on the platform.

Reuses the episodes and protocol of experiments.py, runs the configurations in parallel and adds
their rows to results/experiments.json. The submitted configuration replaces the earlier row.
"""
import json, multiprocessing as mp, pickle, sys
sys.path.insert(0, "src")
import numpy as np
from experiments import run, population_weights, Predictor, with_prior, make_episodes

WORK, DATA, OUT = "data/v1/work", "data/v1", "results/experiments.json"
V1 = json.load(open(f"{WORK}/final_scales.json"))
V2 = json.load(open(f"{WORK}/v2_scales.json"))
SUB = json.load(open("submission/artifacts/adapt_config.json"))
CONFIGS = {"Submitted configuration": SUB,
           "Simulator-tuned, c=-1, kappa=1": dict(V2, prior_b=-1.0, var_scale=1.0),
           "First model, c=-1": dict(V1, prior_b=-1.0),
           "First model, a=1.8, c=-0.5": dict(V1, prior_a=1.8, prior_b=-0.5)}
RAW = np.load(f"{WORK}/oof_abs.npy") + np.load(f"{WORK}/oof_within.npy")


def job(task):
    name, setting = task
    if setting == "val":
        eps = with_prior(pickle.load(open(f"{WORK}/eps_real_val.pkl", "rb")), RAW)
        key = name
    else:
        eps = with_prior(make_episodes(DATA, n=200, seed=2), RAW)
        key = f"[1-4 subjects, 90-360 items] {name}"
    return key, run(eps, lambda: Predictor(CONFIGS[name]))


if __name__ == "__main__":
    tasks = [(n, "val") for n in CONFIGS] + [("Submitted configuration", "wide")]
    with mp.get_context("fork").Pool(len(tasks)) as pool:
        out = dict(pool.map(job, tasks))
    res = json.load(open(OUT))
    res.update(out)
    val = with_prior(pickle.load(open(f"{WORK}/eps_real_val.pkl", "rb")), RAW)
    ybar = np.array([np.clip(p["eval_y"].mean(), 0.005, 0.995) for ep in val for p in ep])
    w = population_weights(ybar, 1.2, 2.8)
    res["reweighted"] = {k: float(np.dot(res[k]["pair_alc"], w)) for k in
                         ["Previous model (first submission)", "Full model"] + list(CONFIGS)}
    json.dump(res, open(OUT, "w"))
    for k, r in out.items():
        print(f"{k:52s} ALC={r['alc']:.4f} ±{r['se']:.4f}  {np.round(r['per_budget'], 4).tolist()}")
    print("reweighted", {k: round(v, 4) for k, v in res["reweighted"].items()})
