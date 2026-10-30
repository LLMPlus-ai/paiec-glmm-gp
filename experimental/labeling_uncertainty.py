"""Streaming acquisition: quantile-thresholded uncertainty sampling.

Candidates arrive one at a time in a fixed random order. For each subject-
benchmark pair we keep the uncertainty scores -|p - 0.5| of the candidates seen
so far, where p is the prediction the platform computed with the labels already
acquired. A candidate is bought when its score is in the top fraction
KAPPA * labels_remaining / items_remaining of that history, so the policy
prefers informative items while still spending the whole budget. The first
WARMUP candidates of a pair, and any call without history, fall back to the
platform's own random rule (with a deterministic hash instead of a RNG). When
every remaining candidate is needed to fill the budget, it always buys.
"""

import hashlib
import json

KAPPA = 1.5
WARMUP = 3
_HISTORY = {}


def _uniform(input, context):
    key = json.dumps([context, input], sort_keys=True, separators=(",", ":"), default=str)
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2 ** 64


def acquisition_function(input: list, prediction: float = None, labeled: list = None,
                         context: dict = None) -> bool:
    try:
        context = context or {}
        remaining = int(context.get("labels_remaining", 0))
        items_left = int(context.get("items_remaining", 1))
        if remaining <= 0:
            return False
        if items_left <= remaining:
            return True
        frac = min(1.0, KAPPA * remaining / max(1, items_left))
        pair = (str(context.get("subject_id")), str(context.get("benchmark_id")))
        hist = _HISTORY.setdefault(pair, [])
        if prediction is None:
            return bool(_uniform(input, context) < remaining / items_left)
        score = -abs(float(prediction) - 0.5)
        hist.append(score)
        if len(hist) <= WARMUP:
            return bool(_uniform(input, context) < frac)
        ordered = sorted(hist)
        cut = ordered[min(len(ordered) - 1, int((1.0 - frac) * len(ordered)))]
        return bool(score >= cut)
    except Exception:
        return bool((context or {}).get("labels_remaining", 0) > 0)
