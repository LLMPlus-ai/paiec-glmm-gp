"""Parallel episode evaluation for tuning: one process per episode batch, BLAS pinned to one thread."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import multiprocessing as mp
import numpy as np
from simulate import WEIGHTS, Predictor, run_episode

_EPS = None


def _init(eps):
    global _EPS
    _EPS = eps


def _one(args):
    ei, seed, scales, cls = args
    rng = np.random.default_rng([seed, ei])
    return run_episode(_EPS[ei], (cls or Predictor)(scales), "random", rng)


class Pool:
    def __init__(self, eps, procs=16):
        self.n = len(eps)
        self.pool = mp.get_context("fork").Pool(procs, initializer=_init, initargs=(eps,))

    def briers(self, scales, seeds=(0, 1), cls=None):
        jobs = [(e, s, scales, cls) for s in seeds for e in range(self.n)]
        res = self.pool.map(_one, jobs, chunksize=4)
        k = len(seeds)
        return [np.concatenate(res[i * self.n:(i + 1) * self.n]) for i in range(k)]

    def score(self, scales, seeds=(0, 1), cls=None):
        return float(np.mean([(b @ np.asarray(WEIGHTS)).mean() for b in self.briers(scales, seeds, cls)]))
