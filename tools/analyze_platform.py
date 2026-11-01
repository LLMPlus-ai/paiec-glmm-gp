"""Compare configurations across formative platform runs.

Each run reports Brier ALC per subject-benchmark pair, and the pairs differ from run to run. This
fits ALC ~ benchmark + configuration by least squares, so a configuration is not credited for
having drawn easier benchmarks, with cluster-robust standard errors by run.

Usage: python analyze_platform.py results/platform_pairs.csv [reference config]
CSV columns: cfg,run,subject,bench,n,alc
"""

import csv
import sys

import numpy as np


def main(path, ref="ctrl"):
    rows = list(csv.DictReader(open(path)))
    cfgs = sorted({r["cfg"] for r in rows if r["cfg"] != ref})
    benches = sorted({r["bench"] for r in rows})
    runs = sorted({r["run"] for r in rows})
    X = np.zeros((len(rows), len(benches) + len(cfgs)))
    y = np.array([float(r["alc"]) for r in rows])
    g = np.array([runs.index(r["run"]) for r in rows])
    for i, r in enumerate(rows):
        X[i, benches.index(r["bench"])] = 1.0
        if r["cfg"] != ref:
            X[i, len(benches) + cfgs.index(r["cfg"])] = 1.0
    XtXi = np.linalg.pinv(X.T @ X)
    beta = XtXi @ X.T @ y
    res = y - X @ beta
    meat = np.zeros_like(XtXi)
    for k in range(len(runs)):
        s = X[g == k].T @ res[g == k]
        meat += np.outer(s, s)
    cov = XtXi @ meat @ XtXi * len(runs) / max(len(runs) - 1, 1)
    se = np.sqrt(np.diag(cov))
    print(f"{len(rows)} pairs, {len(runs)} runs; difference from '{ref}' (negative is better)")
    order = sorted(range(len(cfgs)), key=lambda c: beta[len(benches) + c])
    for c in order:
        j = len(benches) + c
        run_alc = {}
        for r in rows:
            if r["cfg"] == cfgs[c]:
                run_alc.setdefault(r["run"], []).append(float(r["alc"]))
        raw = [np.mean(v) for v in run_alc.values()]
        print(f"  {cfgs[c]:12s} {beta[j]:+.4f} +-{se[j]:.4f}  runs={len(raw)} raw mean={np.mean(raw):.4f}")
    ctrl = {}
    for r in rows:
        if r["cfg"] == ref:
            ctrl.setdefault(r["run"], []).append(float(r["alc"]))
    print(f"  {ref:12s} reference     runs={len(ctrl)} raw mean={np.mean([np.mean(v) for v in ctrl.values()]):.4f}")


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
