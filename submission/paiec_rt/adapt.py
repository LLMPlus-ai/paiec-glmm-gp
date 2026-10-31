"""Test-time adaptation: a logistic GLMM with Gaussian-process item effects.

    logit P(y=1 | s, i) = m(s, i) + u[b] + v[s, b] + g[s] + w[b](i) + q[s, b](i)

m is the zero-label prior logit. u is a benchmark offset shared by every
subject evaluated on the benchmark, v a subject-benchmark offset, g a subject
offset shared across benchmarks. The item effect w[b] is shared by all subjects
on benchmark b and correlated across its items through their text embeddings;
the optional q[s, b] is the same construction for one subject (subject-specific
strengths on clusters of similar items):

    Cov(w(i), w(j)) = tau_item^2 * (rho * exp(-|e_i - e_j|^2 / (2 ell)) + (1 - rho) * [i == j])

so a revealed label also moves predictions for semantically similar items. A
second term, tau_tag^2 * <t_i, t_j>, couples items sharing categorical tags of
item_features (t is a unit-norm tag vector stored after the text embedding).
Text similarity is measured after removing the centroid of the benchmark's
revealed items, so boilerplate shared by every prompt does not swamp it.
Scales were selected by simulating the evaluation protocol on held-out
training benchmarks. The posterior mode is found by Newton's method; its
Laplace covariance turns the predictive logit into a probability with the
probit approximation, so predictions stay near the prior when evidence is thin.
"""

import math

import numpy as np

DEFAULT_SCALES = {"bench": 1.5, "pair": 0.8, "subject": 0.15, "item": 1.4, "pitem": 0.0,
                  "rho": 0.99, "ell": 0.3, "prior_a": 1.4, "prior_b": 0.0, "tag": 0.0, "emb_dim": 256, "centre_k": -1.0, "var_scale": 1.0}


def _kernel(A, B, ell, emb_dim):
    A1, B1 = A[:, :emb_dim], B[:, :emb_dim]
    d2 = np.maximum(0.0, 2.0 - 2.0 * (A1 @ B1.T))  # unit vectors: |a-b|^2 = 2 - 2 cos
    return np.exp(-d2 / (2.0 * ell))


def _centre(E, c):
    """Unit vectors after removing the benchmark centroid (boilerplate shared by its items)."""
    X = E - c
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def _tags(A, B, emb_dim):
    """Overlap of the unit-norm tag vectors stored after the text embedding (0 when absent)."""
    return A[:, emb_dim:] @ B[:, emb_dim:].T


class Posterior:
    def __init__(self, obs, scales=None, max_iter=40):
        """obs: list of (subject_key, bench_key, item_key, embedding, prior_logit, y)."""
        sc = self.sc = dict(DEFAULT_SCALES, **(scales or {}))
        self.index = {}
        self.blocks = {}  # (family, group) -> (item keys, embeddings, offset, K^-1, scale)
        if not obs:
            self.mean = np.zeros(0)
            self.cov = np.zeros((0, 0))
            return
        prec = []

        def add(key, scale):
            j = self.index.get(key)
            if j is None:
                j = self.index[key] = len(prec)
                prec.append(1.0 / scale ** 2)
            return j

        ind = [(add(("bench", b), sc["bench"]), add(("pair", (s, b)), sc["pair"]),
                add(("subject", s), sc["subject"])) for s, b, i, e, m, y in obs]
        families = [("item", lambda s, b: b, sc["item"])]
        if sc.get("pitem", 0.0) > 0:
            families.append(("pitem", lambda s, b: (s, b), sc["pitem"]))
        groups = {}
        for s, b, i, e, m, y in obs:
            for fam, gkey, scale in families:
                d = groups.setdefault((fam, gkey(s, b)), {})
                if i not in d:
                    d[i] = e
        offset = len(prec)
        P_blocks = []
        for (fam, g), d in groups.items():
            scale = sc[fam]
            keys = list(d)
            E = np.stack([np.asarray(d[k], dtype=np.float64) for k in keys])
            d = sc["emb_dim"]
            # The centroid is shrunk towards zero while few items have been revealed.
            c = E[:, :d].sum(0) / (len(keys) + sc["centre_k"]) if sc["centre_k"] >= 0 else np.zeros(d)
            X = _centre(E[:, :d], c) if sc["centre_k"] >= 0 else E[:, :d]
            K = scale ** 2 * (sc["rho"] * _kernel(X, X, sc["ell"], d) + (1 - sc["rho"]) * np.eye(len(keys)))
            if fam == "item":
                K = K + sc["tag"] ** 2 * _tags(E, E, d)
            Kinv = np.linalg.inv(K + 1e-8 * np.eye(len(keys)))
            self.blocks[(fam, g)] = (keys, E, offset, Kinv, scale, X, c)
            for t, k in enumerate(keys):
                self.index[(fam, g, k)] = offset + t
            P_blocks.append((offset, Kinv))
            offset += len(keys)
        n = self.n = offset
        P = np.zeros((n, n))
        P[np.arange(len(prec)), np.arange(len(prec))] = prec
        for off, Kinv in P_blocks:
            P[off:off + len(Kinv), off:off + len(Kinv)] = Kinv
        J = np.zeros((len(obs), n))
        for r, ((jb, jp, js), (s, b, i, e, m, y)) in enumerate(zip(ind, obs)):
            J[r, jb] = J[r, jp] = J[r, js] = 1.0
            for fam, gkey, _ in families:
                J[r, self.index[(fam, gkey(s, b), i)]] = 1.0
        mvec = np.asarray([o[4] for o in obs], dtype=np.float64)
        yvec = np.asarray([o[5] for o in obs], dtype=np.float64)
        x = np.zeros(n)
        for _ in range(max_iter):
            p = 1.0 / (1.0 + np.exp(-(mvec + J @ x)))
            grad = P @ x + J.T @ (p - yvec)
            H = P + J.T @ (J * (p * (1 - p))[:, None])
            step = np.linalg.solve(H, grad)
            x -= step
            if np.abs(step).max() < 1e-6:
                break
        p = 1.0 / (1.0 + np.exp(-(mvec + J @ x)))
        H = P + J.T @ (J * (p * (1 - p))[:, None])
        self.mean = x
        self.cov = np.linalg.inv(H)

    def predict_logit(self, s, b, i, e, m):
        """Posterior mean and variance of the target's logit."""
        sc = self.sc
        coef = {}
        extra = 0.0
        for g, k in (("bench", b), ("pair", (s, b)), ("subject", s)):
            j = self.index.get((g, k))
            if j is None:
                extra += sc[g] ** 2
            else:
                coef[j] = coef.get(j, 0.0) + 1.0
        fams = [("item", b)] + ([("pitem", (s, b))] if sc.get("pitem", 0.0) > 0 else [])
        e = np.asarray(e, dtype=np.float64)
        for fam, g in fams:
            blk = self.blocks.get((fam, g))
            if blk is None:
                extra += sc[fam] ** 2
                if fam == "item":
                    extra += sc["tag"] ** 2 * float(e[sc["emb_dim"]:] @ e[sc["emb_dim"]:])
                continue
            keys, E, off, Kinv, scale, X, c = blk
            d = sc["emb_dim"]
            x_t = _centre(e[None, :d], c) if sc["centre_k"] >= 0 else e[None, :d]
            k_t = scale ** 2 * sc["rho"] * _kernel(x_t, X, sc["ell"], d)[0]
            prior_var = scale ** 2
            if fam == "item":
                k_t = k_t + sc["tag"] ** 2 * _tags(e[None, :], E, d)[0]
                prior_var += sc["tag"] ** 2 * float(e[d:] @ e[d:])
            j = self.index.get((fam, g, i))
            if j is not None:
                k_t[j - off] += scale ** 2 * (1 - sc["rho"])
            a = Kinv @ k_t
            for t in range(len(keys)):
                coef[off + t] = coef.get(off + t, 0.0) + a[t]
            extra += max(0.0, prior_var - float(k_t @ a))
        if not coef:
            return m, extra
        idx = np.fromiter(coef.keys(), dtype=np.int64)
        c = np.fromiter(coef.values(), dtype=np.float64)
        mu = m + float(c @ self.mean[idx])
        var = extra + float(c @ self.cov[np.ix_(idx, idx)] @ c)
        return mu, var

    def predict(self, s, b, i, e, m):
        mu, var = self.predict_logit(s, b, i, e, m)
        z = mu / math.sqrt(1.0 + self.sc["var_scale"] * math.pi * var / 8.0)
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))

