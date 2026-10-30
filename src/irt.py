"""Hierarchical Rasch model fitted by L-BFGS (numpy + scipy).

    logit P(y=1) = theta_name[model] + theta_ne[model, effort] + theta_subj[subject]
                   - (mu_bench[benchmark] + b_item[item])

Gaussian priors shrink each level. theta_name transfers across benchmarks and
harnesses; theta_ne adds the reasoning-effort setting; theta_subj is the full
configuration (harness, version, access date). Item and benchmark difficulties
are nuisance parameters that link abilities across benchmarks.
"""

import numpy as np
from scipy.optimize import minimize

PRIOR_SD = {"name": 1.5, "ne": 0.5, "subj": 0.7, "bench": 3.0, "item": 1.5}


def fit_rasch(name_idx, ne_idx, subj_idx, bench_idx, item_idx, y, w, sizes, maxiter=400):
    n_name, n_ne, n_subj, n_bench, n_item = sizes
    offs = np.cumsum([0, n_name, n_ne, n_subj, n_bench, n_item])
    prec = np.concatenate([
        np.full(n_name, 1 / PRIOR_SD["name"] ** 2), np.full(n_ne, 1 / PRIOR_SD["ne"] ** 2),
        np.full(n_subj, 1 / PRIOR_SD["subj"] ** 2), np.full(n_bench, 1 / PRIOR_SD["bench"] ** 2),
        np.full(n_item, 1 / PRIOR_SD["item"] ** 2)])
    y = y.astype(np.float64)
    w = w.astype(np.float64)

    def unpack(x):
        return [x[offs[k]:offs[k + 1]] for k in range(5)]

    def f(x):
        tn, te, ts, mb, bi = unpack(x)
        z = tn[name_idx] + te[ne_idx] + ts[subj_idx] - mb[bench_idx] - bi[item_idx]
        p = 1 / (1 + np.exp(-z))
        ll = w * (np.logaddexp(0, z) - y * z)
        g = w * (p - y)
        grad = np.concatenate([
            np.bincount(name_idx, g, n_name), np.bincount(ne_idx, g, n_ne),
            np.bincount(subj_idx, g, n_subj), -np.bincount(bench_idx, g, n_bench),
            -np.bincount(item_idx, g, n_item)])
        return ll.sum() + 0.5 * (prec * x * x).sum(), grad + prec * x

    x0 = np.zeros(offs[-1])
    res = minimize(f, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
    tn, te, ts, mb, bi = unpack(res.x)
    # Diagonal Laplace precision -> posterior sd, used as a reliability feature.
    z = tn[name_idx] + te[ne_idx] + ts[subj_idx] - mb[bench_idx] - bi[item_idx]
    p = 1 / (1 + np.exp(-z))
    h = w * p * (1 - p)
    sd = lambda idx, n, s: 1 / np.sqrt(np.bincount(idx, h, n) + 1 / s ** 2)
    return {
        "theta_name": tn, "theta_ne": te, "theta_subj": ts, "mu_bench": mb, "b_item": bi,
        "sd_name": sd(name_idx, n_name, PRIOR_SD["name"]),
        "sd_ne": sd(ne_idx, n_ne, PRIOR_SD["ne"]),
        "sd_subj": sd(subj_idx, n_subj, PRIOR_SD["subj"]),
        "n_name": np.bincount(name_idx, None, n_name), "n_ne": np.bincount(ne_idx, None, n_ne),
        "n_subj": np.bincount(subj_idx, None, n_subj),
        "converged": bool(res.success), "nll": float(res.fun),
    }
