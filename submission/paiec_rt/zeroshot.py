"""Zero-label prior: P(correct | subject, item) before any test label is seen.

Feature vector = subject metadata + hierarchical Rasch abilities fitted on the
public training benchmarks + item text statistics + a ridge prediction of item
difficulty from the static text embedding + embedding principal components.
A LightGBM model trained with leave-benchmark-out features maps it to a logit.
"""

import json
import math
import os

import numpy as np

from . import features as F
from .gbdt import FlatForest
from .textemb import StaticEmbedder

ABILITY_NAMES = [
    "a_th_name", "a_sd_name", "a_logn_name", "a_th_ne", "a_sd_ne", "a_logn_ne",
    "a_th_subj", "a_sd_subj", "a_logn_subj", "a_th_total", "a_th_provider", "a_known_name",
]
N_PCA = 16
FEATURE_NAMES = (F.SUBJECT_NUMERIC_NAMES + ABILITY_NAMES + F.ITEM_NUMERIC_NAMES
                 + ["i_pred_diff", "x_irt_logit"] + ["e_pc%d" % k for k in range(N_PCA)])


class AbilityTable:
    """Lookup of fitted abilities by model name, name+effort and full subject key."""

    def __init__(self, spec):
        self.name = spec["name"]          # key -> [theta, sd, n]
        self.ne = spec["ne"]
        self.subj = spec["subj"]
        self.provider = spec["provider"]  # normalised provider -> mean theta_name

    def features(self, subject):
        nk = F.model_key(subject)
        ek = F.model_effort_key(subject)
        sk = F.subject_key(subject)
        nan = float("nan")
        tn, sn, nn = self.name.get(nk, (nan, nan, 0))
        te, se, ne = self.ne.get(ek, (nan, nan, 0))
        ts, ss, ns = self.subj.get(sk, (nan, nan, 0))
        known = not math.isnan(tn)
        total = (tn + (0.0 if math.isnan(te) else te) + (0.0 if math.isnan(ts) else ts)) if known else nan
        prov = self.provider.get(F.norm(subject.get("provider", "")), nan)
        return [tn, sn, math.log1p(nn), te, se, math.log1p(ne), ts, ss, math.log1p(ns),
                total, prov, float(known)]


class ZeroShot:
    def __init__(self, art_dir):
        with open(os.path.join(art_dir, "abilities.json")) as f:
            self.abilities = AbilityTable(json.load(f))
        z = np.load(os.path.join(art_dir, "text_models.npz"))
        self.ridge_w = z["ridge_w"]
        self.ridge_b = float(z["ridge_b"])
        self.ridge_mu = z["ridge_mu"]
        self.ridge_sd = z["ridge_sd"]
        self.pca_mean = z["pca_mean"]
        self.pca_comp = z["pca_comp"]
        self.forest = FlatForest(os.path.join(art_dir, "gbdt.json"))
        within = os.path.join(art_dir, "gbdt_within.json")
        self.forest_within = FlatForest(within) if os.path.exists(within) else None
        with open(os.path.join(art_dir, "calibration.json")) as f:
            self.calib = json.load(f)
        self.embedder = StaticEmbedder(os.path.join(art_dir, "potion"))
        self._item_cache = {}
        self._subj_cache = {}
        self._raw_cache = {}

    def item_part(self, item):
        key = F.item_key(item)
        hit = self._item_cache.get(key)
        if hit is None:
            emb = self.embedder.embed(F.item_text_for_embedding(dict(item, interactors="")))
            num = np.asarray(F.item_numeric(item), dtype=np.float64)
            content_num = np.nan_to_num(num)
            content_num[list(F.ITEM_INTERACTOR_COLS)] = 0.0  # ridge sees item content only
            x = np.concatenate([emb.astype(np.float64), content_num])
            diff = float(((x - self.ridge_mu) / self.ridge_sd) @ self.ridge_w + self.ridge_b)
            pcs = (emb.astype(np.float64) - self.pca_mean) @ self.pca_comp.T
            hit = (num, diff, pcs, emb.astype(np.float64))
            if len(self._item_cache) < 100000:
                self._item_cache[key] = hit
        return hit

    def embedding(self, item):
        return self.item_part(item)[3]

    def raw(self, subject, item):
        """Prior logit before the adaptation layer's affine map: absolute + within model."""
        key = (F.subject_key(subject), F.item_key(item))
        hit = self._raw_cache.get(key)
        if hit is None:
            x = self.feature_vector(subject, item)[None, :]
            hit = float(self.forest.raw_score(x)[0])
            if self.forest_within is not None:
                hit += float(self.forest_within.raw_score(x)[0])
            if len(self._raw_cache) < 200000:
                self._raw_cache[key] = hit
        return hit

    def subject_part(self, subject):
        key = F.subject_key(subject)
        hit = self._subj_cache.get(key)
        if hit is None:
            hit = (F.subject_numeric(subject), self.abilities.features(subject))
            self._subj_cache[key] = hit
        return hit

    def feature_vector(self, subject, item):
        s_num, ab = self.subject_part(subject)
        i_num, diff, pcs, _ = self.item_part(item)
        total = ab[9]
        irt = total - diff if not math.isnan(total) else float("nan")
        return np.concatenate([np.asarray(s_num, dtype=np.float64), np.asarray(ab, dtype=np.float64),
                               i_num, [diff, irt], pcs])

    def logit(self, subject, item):
        x = self.feature_vector(subject, item)
        raw = float(self.forest.raw_score(x[None, :])[0])
        return self.calib["a"] * raw + self.calib["b"]

    def logits(self, pairs):
        if not pairs:
            return np.zeros(0)
        X = np.stack([self.feature_vector(s, i) for s, i in pairs])
        return self.calib["a"] * self.forest.raw_score(X) + self.calib["b"]
