"""Streaming acquisition policies evaluated in the simulator (same rules as labeling.py)."""
import numpy as np


class Quantile:
    """Accept when the candidate's score is in the top fraction of scores seen so far,
    where the fraction tracks labels_remaining / items_remaining (times kappa)."""

    def __init__(self, score, kappa=1.5, warm=3):
        self.score, self.kappa, self.warm = score, kappa, warm
        self.seen = {}

    def __call__(self, p, ctx):
        if ctx["labels_remaining"] <= 0:
            return False
        if ctx["items_remaining"] <= ctx["labels_remaining"]:
            return True
        s = self.score(p, ctx)
        hist = self.seen.setdefault(ctx["pair"], [])
        hist.append(s)
        frac = min(1.0, self.kappa * ctx["labels_remaining"] / ctx["items_remaining"])
        if len(hist) <= self.warm:
            return bool(np.random.random() < frac)
        return bool(s >= np.quantile(hist, 1.0 - frac))


uncertainty = lambda p, ctx: -abs(p - 0.5)
variance = lambda p, ctx: ctx["logit_var"]
accept_all = lambda p, ctx: ctx["labels_remaining"] > 0
