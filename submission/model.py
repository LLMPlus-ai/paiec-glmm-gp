"""PAIEC submission: zero-label prior + hierarchical Bayesian test-time adaptation.

predict([subject, item], labeled) returns P(correct):
  1. A zero-label prior logit from two LightGBM models (evaluated with numpy)
     over subject metadata, abilities fitted on the public Measurement Data Bank,
     and item text features (static Model2Vec embeddings computed in numpy).
  2. A logistic GLMM fitted to every revealed label in `labeled`: benchmark,
     subject-benchmark, and subject offsets plus a Gaussian-process item effect
     over text embeddings and item_features tags. The posterior predictive
     (Laplace + probit) is returned.

The posterior depends only on `labeled`, so it is computed once per distinct
label set and reused across targets. Only the Python standard library and numpy
are required; no network access is used.
"""

import json
import math
import os
import sys
import zlib

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from paiec_rt import features as F  # noqa: E402
from paiec_rt.adapt import Posterior  # noqa: E402
from paiec_rt.zeroshot import ZeroShot  # noqa: E402

_ART = os.path.join(_HERE, "artifacts")
_STATE = {"zs": None, "cfg": None, "post": {}}
P_MIN, P_MAX = 0.005, 0.995


def _load():
    if _STATE["zs"] is None:
        with open(os.path.join(_ART, "adapt_config.json")) as f:
            _STATE["cfg"] = json.load(f)
        _STATE["zs"] = ZeroShot(_ART)
    return _STATE["zs"], _STATE["cfg"]


def _prior(zs, cfg, subject, item):
    return cfg["prior_a"] * zs.raw(subject, item) + cfg["prior_b"]


def _vector(zs, item):
    """Text embedding followed by the item_features tag vector (see paiec_rt.adapt)."""
    return np.concatenate([zs.embedding(item), F.token_vector(item.get("item_features", "") or "")])


def _fingerprint(labeled):
    h = 0
    for entry in labeled:
        (s, it), y = entry
        key = "%s\x1e%s\x1e%s" % (F.subject_key(s), F.item_key(it), y)
        h = zlib.crc32(key.encode("utf-8", "ignore"), h)
    return (len(labeled), h)


def _posterior(zs, cfg, labeled):
    fp = _fingerprint(labeled)
    post = _STATE["post"].get(fp)
    if post is None:
        obs = []
        for (s, it), y in labeled:
            if y not in (0, 1, 0.0, 1.0, True, False):
                continue
            obs.append((F.subject_key(s), it.get("benchmark_id", "") or "", F.item_key(it),
                        _vector(zs, it), _prior(zs, cfg, s, it), int(y)))
        post = Posterior(obs, cfg)
        if len(_STATE["post"]) > 8:
            _STATE["post"].clear()
        _STATE["post"][fp] = post
    return post


def _fallback(subject, item, labeled):
    """Beta(1,1)-smoothed mean of matching labels; only used if the model fails."""
    try:
        sk, bk = F.subject_key(subject), item.get("benchmark_id", "")
        hits = [int(y) for (s, it), y in labeled
                if F.subject_key(s) == sk and it.get("benchmark_id", "") == bk]
        return (sum(hits) + 1.0) / (len(hits) + 2.0)
    except Exception:
        return 0.5


def predict(input: list, labeled: list = None) -> float:
    subject, item = input[0], input[1]
    labeled = labeled or []
    try:
        zs, cfg = _load()
        post = _posterior(zs, cfg, labeled)
        p = post.predict(F.subject_key(subject), item.get("benchmark_id", "") or "", F.item_key(item),
                         _vector(zs, item), _prior(zs, cfg, subject, item))
        if not math.isfinite(p):
            raise ValueError("non-finite prediction")
    except Exception:
        p = _fallback(subject, item, labeled)
    return float(min(P_MAX, max(P_MIN, p)))
