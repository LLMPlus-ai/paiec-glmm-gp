"""Compare configurations across formative platform runs.

Each run reports Brier ALC per subject-benchmark pair, and the pairs differ from run to run. This
fits ALC ~ benchmark + configuration by least squares, so a configuration is not credited for
having drawn easier benchmarks, with cluster-robust standard errors by run.

Usage: python analyze_platform.py [results/platform_runs.txt] [reference config]
Each input line: run config (benchmark suffix, ALC) repeated per pair. Every run with a reported
score is kept, including runs the platform later marked as failed.
"""

import sys

import numpy as np


def load(path, before=None):
    rows = []
    for line in open(path):
        t = line.split()
        if before is None or int(t[0]) < before:
            rows += [(t[1], t[0], t[i], float(t[i + 1])) for i in range(2, len(t), 2)]
    return rows


def fit(path="results/platform_runs.txt", ref="ctrl", before=None):
    """before: keep only runs with a smaller submission ID."""
    rows = load(path, before)
    cfgs = sorted({r[0] for r in rows if r[0] != ref})
    benches = sorted({r[2] for r in rows})
    runs = sorted({r[1] for r in rows})
    X = np.zeros((len(rows), len(benches) + len(cfgs)))
    y = np.array([r[3] for r in rows])
    g = np.array([runs.index(r[1]) for r in rows])
    for i, r in enumerate(rows):
        X[i, benches.index(r[2])] = 1.0
        if r[0] != ref:
            X[i, len(benches) + cfgs.index(r[0])] = 1.0
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    res = y - X @ beta
    meat = np.zeros_like(XtXi)
    for k in range(len(runs)):
        s = X[g == k].T @ res[g == k]
        meat += np.outer(s, s)
    cov = XtXi @ meat @ XtXi * len(runs) / max(len(runs) - 1, 1)
    out = {}
    for c in [ref] + cfgs:
        means = {}
        for r in rows:
            if r[0] == c:
                means.setdefault(r[1], []).append(r[3])
        raw = [float(np.mean(v)) for v in means.values()]
        j = len(benches) + cfgs.index(c) if c != ref else None
        out[c] = {"diff": 0.0 if j is None else float(beta[j]), "se": 0.0 if j is None else float(np.sqrt(cov[j, j])),
                  "runs": len(raw), "raw": float(np.mean(raw)), "lo": min(raw), "hi": max(raw)}
    return out, len(rows), len(runs), benches


def main(path="results/platform_runs.txt", ref="ctrl"):
    out, n_pairs, n_runs, _ = fit(path, ref)
    print(f"{n_pairs} pairs, {n_runs} runs; difference from '{ref}' (negative is better)")
    for c, r in sorted(out.items(), key=lambda kv: kv[1]["diff"]):
        print(f"  {c:10s} {r['diff']:+.4f} +-{r['se']:.4f}  runs={r['runs']:2d}  raw mean={r['raw']:.4f}  range={r['lo']:.3f}-{r['hi']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
