"""End-to-end local evaluation of a submission directory on Measurement Data Bank data.

Builds runtime-shaped inputs (all fields strings, '' when missing; anonymous
benchmark ids) from the raw tables, then runs the streaming protocol with the
submission's own predict() and acquisition_function() (wrapped by the official
AcquisitionHook from the baseline repository). Reports per-budget Brier, Brier
ALC averaged over pairs, ECE, and wall-clock time per call.

Usage:
  python local_eval.py SUBMISSION_DIR MEASUREMENT_DB DATA_DIR [--fold K] [--episodes N]
      [--seed S] [--split pair|bench] [--baseline-repo PATH]

With --fold K only benchmarks of fold K are used. Artifacts trained without
fold K (see train_fold_artifacts) give an honest held-out estimate of the
runtime path; the submitted artifacts (trained on all folds) give a smoke test.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BUDGETS = (0, 1, 3, 7, 15, 31)
WEIGHTS = (0.1, 0.2, 0.2, 0.2, 0.2, 0.1)
SUBJECT_FIELDS = ["normalized_name", "provider", "release_date", "access_date", "harness",
                  "harness_version", "reasoning_effort", "subject_features_extra"]


def s_(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return str(v)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def anon(text, prefix):
    return prefix + "_" + hashlib.sha256(text.encode()).hexdigest()[:6]


def build_pairs(args):
    rows = pd.read_parquet(os.path.join(args.data, "work", "rows.parquet"),
                           columns=["slug", "subject_id", "skey", "item_id", "trial", "interactors", "y", "year", "fold"])
    if args.fold is not None:
        rows = rows[rows["fold"] == args.fold]
    rows = rows[rows["year"].isin(["2025", "2026"])]
    n_items = rows.groupby(["slug", "skey"])["item_id"].transform("nunique")
    return rows[n_items >= 80]


def episode_specs(rows, rng, n):
    pairs = rows.groupby(["slug", "skey"]).size().reset_index()[["slug", "skey"]]
    out = []
    for _ in range(n):
        chosen, total = [], 0
        for b in rng.permutation(pairs["slug"].unique()):
            subs = pairs.loc[pairs["slug"] == b, "skey"].to_numpy()
            for s in rng.choice(subs, min(len(subs), int(rng.integers(1, 5))), replace=False):
                items = rows.loc[(rows["slug"] == b) & (rows["skey"] == s), "item_id"].unique()
                k = min(len(items), int(rng.integers(90, 360)), 1000 - total)
                if k < 80:
                    continue
                chosen.append((b, s, rng.choice(items, k, replace=False)))
                total += k
            if total >= 920 or len(chosen) >= 12:
                break
        out.append(chosen)
    return out


def item_dicts(mdb, slug, item_ids):
    it = pd.read_parquet(os.path.join(mdb, slug, "formatted_tables", "items.parquet"),
                         columns=["item_id", "content", "item_features"])
    it = it[it["item_id"].isin(set(item_ids))]
    bid = anon(slug, "benchmark")
    return {r.item_id: {"item_content": s_(r.content), "item_features": s_(r.item_features),
                        "benchmark_id": bid} for r in it.itertuples(index=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("mdb")
    ap.add_argument("data")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="pair")
    ap.add_argument("--baseline-repo", default=os.path.join(os.path.dirname(__file__), "..", "..",
                                                             "external", "paiec_baseline"))
    ap.add_argument("--out")
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(args.baseline_repo, "tools"))
    from streaming_ingestion import AcquisitionHook

    sys.path.insert(0, args.submission)
    model = load_module(os.path.join(args.submission, "model.py"), "submission_model")
    lab_path = os.path.join(args.submission, "labeling.py")
    hook = AcquisitionHook(load_module(lab_path, "submission_labeling").acquisition_function
                           if os.path.exists(lab_path) else None)
    print("acquisition mode:", hook.mode, flush=True)

    subj = {}
    rows = build_pairs(args)
    subjects = pd.concat([pd.read_parquet(os.path.join(args.mdb, b, "formatted_tables", "subjects.parquet"))
                          for b in rows["slug"].unique()]).drop_duplicates("subject_id").set_index("subject_id")
    rng = np.random.default_rng(args.seed)
    results, timings = [], []
    for ei, spec in enumerate(episode_specs(rows, rng, args.episodes)):
        pairs = []
        bench_split = {}
        for slug, skey, items in spec:
            df = rows[(rows["slug"] == slug) & (rows["skey"] == skey) & rows["item_id"].isin(set(items))]
            sid = df["subject_id"].iloc[0]
            s = subjects.loc[sid]
            sd = {f: s_(s.get(f)) for f in SUBJECT_FIELDS}
            idict = item_dicts(args.mdb, slug, items)
            if args.split == "pair":
                perm = rng.permutation(items)
                acq = set(perm[: len(perm) // 2])
            else:
                if slug not in bench_split:
                    bench_split[slug] = set(rng.choice(items, len(items) // 2, replace=False))
                acq = bench_split[slug]
            mk = lambda r: [sd, dict(idict[r.item_id], interactors=s_(r.interactors))]
            ev = [(mk(r), int(r.y)) for r in df[~df["item_id"].isin(acq)].itertuples(index=False)]
            acq_df = df[df["item_id"].isin(acq)].sample(frac=1.0, random_state=int(rng.integers(1 << 30)))
            acq_df = acq_df.drop_duplicates("item_id")
            stream = [(mk(r), int(r.y)) for r in acq_df.itertuples(index=False)]
            pairs.append({"subject_id": anon(skey, "subject"), "benchmark_id": idict[items[0]]["benchmark_id"]
                          if items[0] in idict else anon(slug, "benchmark"), "eval": ev, "stream": stream,
                          "cursor": 0, "acquired": 0, "slug": slug})
        labeled = []
        brier = np.zeros((len(pairs), len(BUDGETS)))
        ece_parts = []
        for bi, n in enumerate(BUDGETS):
            if n > 0:
                for pr in pairs:
                    while pr["acquired"] < n and pr["cursor"] < len(pr["stream"]):
                        inp, y = pr["stream"][pr["cursor"]]
                        ctx = {"subject_id": pr["subject_id"], "benchmark_id": pr["benchmark_id"],
                               "labels_acquired": pr["acquired"], "labels_remaining": 31 - pr["acquired"],
                               "max_labels": 31, "items_remaining": len(pr["stream"]) - pr["cursor"]}
                        if hook.mode == "random":
                            key = json.dumps([ctx, inp], sort_keys=True, separators=(",", ":"))
                            u = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2 ** 64
                            q = u < min(1, ctx["labels_remaining"] / ctx["items_remaining"])
                        else:
                            t0 = time.time()
                            prob = float(model.predict(inp, labeled)) if hook.needs_prediction else None
                            q = hook(inp, prob, labeled, ctx)
                            timings.append(("acquire", time.time() - t0))
                        pr["cursor"] += 1
                        if q:
                            labeled.append([inp, y])
                            pr["acquired"] += 1
            for pi, pr in enumerate(pairs):
                cache, preds, ys = {}, [], []
                for inp, y in pr["eval"]:
                    key = json.dumps(inp, sort_keys=True)
                    if key not in cache:
                        t0 = time.time()
                        cache[key] = float(model.predict(inp, labeled))
                        timings.append(("evaluate", time.time() - t0))
                        assert 0.0 <= cache[key] <= 1.0
                    preds.append(cache[key])
                    ys.append(y)
                preds, ys = np.asarray(preds), np.asarray(ys)
                brier[pi, bi] = np.mean((preds - ys) ** 2)
                ece_parts.append((bi, preds, ys))
        alc = brier @ np.asarray(WEIGHTS)
        for pi, pr in enumerate(pairs):
            results.append({"episode": ei, "slug": pr["slug"], "n_eval": len(pr["eval"]), "alc": alc[pi],
                            **{f"B{n}": brier[pi, k] for k, n in enumerate(BUDGETS)}})
        print(f"episode {ei}: pairs={len(pairs)} mean ALC={alc.mean():.4f} per-budget={np.round(brier.mean(0), 4)}",
              flush=True)
    res = pd.DataFrame(results)
    t = pd.DataFrame(timings, columns=["kind", "sec"])
    print("\nOVERALL pairs", len(res), "Brier ALC", round(res["alc"].mean(), 4),
          {f"B{n}": round(res[f"B{n}"].mean(), 4) for n in BUDGETS})
    print("time per call (s):", t.groupby("kind")["sec"].describe()[["count", "mean", "50%", "max"]].round(4).to_string())
    if args.out:
        res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
