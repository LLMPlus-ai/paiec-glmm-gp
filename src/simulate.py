"""Simulate the PAIEC streaming evaluation on held-out training benchmarks.

Mirrors the official protocol (tools/streaming_ingestion.py + competition page):
  * test-like pairs: 2025-2026 subjects with >= 80 distinct items on a benchmark
    whose prior predictions are out-of-fold (benchmark never seen in training);
  * each episode samples several pairs (several subjects per benchmark, several
    benchmarks) under a cap of 1,000 unique subject-item pairs;
  * per pair, items are split 50/50 into acquisition / evaluation pools; all
    trials of an item stay together; evaluation targets are every trial;
  * candidates stream in a fixed random order; the acquisition policy accepts or
    skips; the default policy is the platform's random rule
    (query with probability labels_remaining / items_remaining);
  * checkpoints 0,1,3,7,15,31 with nested evidence; `labeled` contains the
    acquired labels of every pair in the episode;
  * Brier per pair per budget, ALC = .1B0+.2B1+.2B3+.2B7+.2B15+.1B31, averaged
    equally over pairs.
"""

import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "submission"))
from paiec_rt.adapt import Posterior  # noqa: E402

BUDGETS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)
CAP_UNIQUE = 1000


def load_sim_data(data_dir):
    work = os.path.join(data_dir, "work")
    rows = pd.read_parquet(os.path.join(work, "rows.parquet"))
    rows["raw"] = np.load(os.path.join(work, "oof_raw.npy"))
    items = pd.read_parquet(os.path.join(data_dir, "items.parquet"), columns=["item_id"])
    rows["erow"] = pd.Index(items["item_id"]).get_indexer(rows["item_id"])
    rows["ridx"] = np.arange(len(rows))
    rows["ikey"] = rows["item_id"].astype(str) + "|" + rows["interactors"].fillna("").astype(str)
    g = rows.groupby(["slug", "skey"])
    rows["n_items_pair"] = g["item_id"].transform("nunique")
    modern = rows["year"].isin(["2025", "2026"])
    cand = rows[modern & (rows["n_items_pair"] >= 80)]
    pairs = cand.groupby(["slug", "skey"]).size().reset_index()[["slug", "skey"]]
    by_pair = {k: v for k, v in cand.groupby(["slug", "skey"])}
    E = np.load(os.path.join(work, "emb.npy")).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
    tags = os.path.join(work, "tags.npy")
    if os.path.exists(tags):
        E = np.hstack([E, np.load(tags)])
    return pairs, by_pair, E


def sample_episode(pairs, by_pair, E, rng, split="pair", subj_range=(1, 5), item_range=(90, 360)):
    """Pick pairs (several per benchmark) and subsample items under the cap."""
    benches = pairs["slug"].unique()
    chosen, total = [], 0
    order = rng.permutation(benches)
    for b in order:
        subs = pairs.loc[pairs["slug"] == b, "skey"].to_numpy()
        k = min(len(subs), int(rng.integers(*subj_range)))
        for s in rng.choice(subs, k, replace=False):
            df = by_pair[(b, s)]
            items = df["item_id"].unique()
            n = min(len(items), int(rng.integers(*item_range)))
            if total + n > CAP_UNIQUE:
                n = CAP_UNIQUE - total
            if n < 80:
                continue
            chosen.append((b, s, rng.choice(items, n, replace=False)))
            total += n
        if total >= CAP_UNIQUE - 80 or len(chosen) >= 12:
            break
    episode = []
    bench_split = {}
    for b, s, items in chosen:
        df = by_pair[(b, s)]
        df = df[df["item_id"].isin(set(items))]
        if split == "pair":
            perm = rng.permutation(items)
            acq_items = set(perm[: len(perm) // 2])
        else:  # one split per benchmark, shared by its subjects
            if b not in bench_split:
                allit = by_pair[(b, s)]["item_id"].unique()
                bench_split[b] = set(rng.choice(allit, len(allit) // 2, replace=False))
            acq_items = bench_split[b]
        acq = df[df["item_id"].isin(acq_items)]
        ev = df[~df["item_id"].isin(acq_items)]
        if acq["item_id"].nunique() < 31 or ev.empty:
            continue
        # Candidate stream: one entry per acquisition item, fixed random order;
        # revealing returns one recorded response of that item.
        acq_items_order = rng.permutation(acq["item_id"].unique())
        first = acq.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).drop_duplicates("item_id")
        first = first.set_index("item_id").loc[acq_items_order]
        episode.append({
            "bench": b, "subj": s,
            "stream": list(zip(first["ikey"], E[first["erow"].to_numpy()], first["raw"], first["y"])),
            "eval_ikey": ev["ikey"].to_numpy(), "eval_raw": ev["raw"].to_numpy(),
            "eval_emb": E[ev["erow"].to_numpy()],
            "stream_ridx": first["ridx"].to_numpy(), "eval_ridx": ev["ridx"].to_numpy(),
            "eval_y": ev["y"].to_numpy(),
        })
    return episode


class Predictor:
    """Prior transform + GLMM; `predict_many` is what model.py computes per target."""

    def __init__(self, scales, adapt=True):
        self.scales, self.adapt = dict(scales), adapt
        self.a = self.scales.get("prior_a", 1.0)
        self.b = self.scales.get("prior_b", 0.0)
        self.post = None

    def fit(self, labeled):
        # Cache on the label contents (not object identity: ids of freed lists are reused).
        key = (len(labeled), hash(tuple((o[0], o[1], o[2], o[5]) for o in labeled)))
        if self.post is not None and getattr(self, "_n", None) == key:
            return
        self._n = key
        obs = [(s, bch, ik, e, self.a * raw + self.b, y) for (s, bch, ik, e, raw, y) in labeled]
        self.post = Posterior(obs if self.adapt else [], self.scales)

    def predict(self, s, bch, ik, e, raw):
        return self.post.predict(s, bch, ik, e, self.a * raw + self.b)

    def predict_logit(self, s, bch, ik, e, raw):
        return self.post.predict_logit(s, bch, ik, e, self.a * raw + self.b)


def ece10(p, y):
    """Expected calibration error with 10 equal-width bins (platform diagnostic)."""
    bins = np.minimum((p * 10).astype(int), 9)
    tot = 0.0
    for k in range(10):
        m = bins == k
        if m.any():
            tot += m.sum() * abs(p[m].mean() - y[m].mean())
    return tot / len(p)


def run_episode(ep, predictor, policy="random", rng=None, mode="model", pooling=True, eces=None):
    labeled = []  # (subj, bench, ikey, emb, raw, y)
    cursor = [0] * len(ep)
    acquired = [0] * len(ep)
    briers = np.zeros((len(ep), len(BUDGETS)))
    for bi, n in enumerate(BUDGETS):
        if n > 0:
            for pi, pr in enumerate(ep):
                stream = pr["stream"]
                while acquired[pi] < n and cursor[pi] < len(stream):
                    ik, e, raw, y = stream[cursor[pi]]
                    items_remaining = len(stream) - cursor[pi]
                    labels_remaining = 31 - acquired[pi]
                    if policy == "random":
                        q = rng.random() < min(1.0, labels_remaining / items_remaining)
                    else:
                        predictor.fit(labeled)
                        mu, var = predictor.predict_logit(pr["subj"], pr["bench"], ik, e, raw)
                        p = predictor.predict(pr["subj"], pr["bench"], ik, e, raw)
                        q = policy(p, {"labels_remaining": labels_remaining,
                                       "items_remaining": items_remaining,
                                       "labels_acquired": acquired[pi], "max_labels": 31,
                                       "logit_var": var, "pair": pi})
                    cursor[pi] += 1
                    if q:
                        labeled.append((pr["subj"], pr["bench"], ik, e, raw, int(y)))
                        acquired[pi] += 1
        if mode == "model" and pooling:
            predictor.fit(labeled)
        for pi, pr in enumerate(ep):
            if mode == "model":
                if not pooling:  # ablation: each pair sees only its own labels
                    predictor.fit([o for o in labeled if o[0] == pr["subj"] and o[1] == pr["bench"]])
                cache = {}
                p = np.empty(len(pr["eval_y"]))
                for t, (ik, raw) in enumerate(zip(pr["eval_ikey"], pr["eval_raw"])):
                    if ik not in cache:
                        cache[ik] = predictor.predict(pr["subj"], pr["bench"], ik, pr["eval_emb"][t], raw)
                    p[t] = cache[ik]
            elif mode == "emp_mean":  # official Empirical Mean baseline
                own = [y for (s, b, _, _, _, y) in labeled if s == pr["subj"] and b == pr["bench"]]
                p = np.full(len(pr["eval_y"]), np.mean(own) if own else 0.5)
            else:
                p = np.full(len(pr["eval_y"]), 0.5)
            briers[pi, bi] = np.mean((p - pr["eval_y"]) ** 2)
            if eces is not None:
                eces.append((bi, ece10(p, pr["eval_y"])))
    return briers


def evaluate(episodes, predictor, policy="random", seed=0, mode="model", pooling=True, eces=None):
    rng = np.random.default_rng(seed)
    allb = [run_episode(ep, predictor, policy, rng, mode, pooling, eces) for ep in episodes]
    B = np.concatenate(allb, axis=0)
    alc = B @ np.asarray(WEIGHTS)
    return float(alc.mean()), B.mean(axis=0), alc


def with_prior(episodes, raw):
    """Same episodes, prior logits taken from another per-row array."""
    out = []
    for ep in episodes:
        new = []
        for pr in ep:
            q = dict(pr)
            q["stream"] = [(ik, e, float(raw[r]), y) for (ik, e, _, y), r in zip(pr["stream"], pr["stream_ridx"])]
            q["eval_raw"] = raw[pr["eval_ridx"]]
            new.append(q)
        out.append(new)
    return out


def make_episodes(data_dir, n=200, seed=0, split="pair", **kw):
    pairs, by_pair, E = load_sim_data(data_dir)
    rng = np.random.default_rng(seed)
    eps = []
    while len(eps) < n:
        ep = sample_episode(pairs, by_pair, E, rng, split, **kw)
        if ep:
            eps.append(ep)
    return eps
