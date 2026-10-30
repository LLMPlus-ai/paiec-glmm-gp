"""Consolidate the public Measurement Data Bank into competition-shaped tables.

Reads every benchmark directory under the downloaded measurement-db snapshot and
keeps benchmarks that are publicly released with binary item-level responses
(the eligibility rule of the official baseline's prepare_data.py). Competition
subjects are 2025-2026 base models, so responses are restricted to subjects
released in 2024-2026. Huge benchmarks are bounded by sampling items and capping
repeated trials. Item features are computed from the full item text with the
same code the submission runs (paiec_rt.features), and the embedding text is
stored so embeddings can be computed in a separate step.

Writes:
  catalog.parquet    one row per benchmark directory (eligibility, counts)
  subjects.parquet   one row per subject, the eight visible string fields
  items.parquet      one row per item: slug, embedding text, numeric features
  responses.parquet  one row per kept response (slug, subject, item, trial, y)

Usage:
  python build_data.py <measurement-db dir> <out dir>
"""

import glob
import os
import sys
import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "submission"))
from paiec_rt import features as F  # noqa: E402

MODERN_YEARS = {"2024", "2025", "2026"}
MAX_ITEMS = 4000   # items sampled per benchmark
MAX_TRIALS = 3     # recorded attempts kept per subject-item
SUBJECT_FIELDS = [
    "normalized_name", "provider", "release_date", "access_date", "harness",
    "harness_version", "reasoning_effort", "subject_features_extra",
]


def _s(value):
    """Runtime convention: every field is a string and missing values are ''."""
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return str(value)


def main(root, out):
    os.makedirs(out, exist_ok=True)
    dirs = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob(
        os.path.join(root, "*", "formatted_tables", "benchmarks.parquet")))
    catalog, subj_frames, item_rows, resp_frames = [], [], [], []
    for d in dirs:
        slug = os.path.basename(d)
        ft = os.path.join(d, "formatted_tables")
        b = pd.read_parquet(os.path.join(ft, "benchmarks.parquet")).iloc[0].to_dict()
        rec = {k: _s(b.get(k)) for k in [
            "benchmark_id", "name", "response_type", "granularity", "release",
            "multi_single_turn", "one_line_description", "release_date"]}
        rec["domain"] = _s(list(b["domain"]) if b.get("domain") is not None else "")
        rec["modality"] = _s(list(b["modality"]) if b.get("modality") is not None else "")
        rec["slug"] = slug
        rec["eligible"] = bool(b.get("response_type") == "binary" and b.get("granularity") == "item"
                               and str(b.get("release") or "public") == "public")
        rec["have_tables"] = all(os.path.exists(os.path.join(ft, t + ".parquet"))
                                 for t in ("subjects", "items", "responses"))
        if not (rec["eligible"] and rec["have_tables"]):
            catalog.append(rec)
            continue
        r = pd.read_parquet(os.path.join(ft, "responses.parquet"),
                            columns=["subject_id", "item_id", "trial", "interactors", "response"])
        r = r[r["response"].isin([0.0, 1.0])]
        rec["n_resp_all"] = len(r)
        s = pd.read_parquet(os.path.join(ft, "subjects.parquet"))
        year = s["release_date"].astype(str).str[:4]
        modern = set(s.loc[year.isin(MODERN_YEARS), "subject_id"])
        r = r[r["subject_id"].isin(modern)]
        if r.empty:
            rec["n_resp"] = 0
            catalog.append(rec)
            continue
        rng = np.random.default_rng(zlib.crc32(slug.encode()))
        uniq = r["item_id"].unique()
        if len(uniq) > MAX_ITEMS:
            keep = set(rng.choice(uniq, MAX_ITEMS, replace=False))
            r = r[r["item_id"].isin(keep)]
        r = r.sort_values("trial", kind="stable")
        r = r[r.groupby(["subject_id", "item_id"]).cumcount() < MAX_TRIALS]

        wanted = set(r["item_id"])
        pf = pq.ParquetFile(os.path.join(ft, "items.parquet"))
        for batch in pf.iter_batches(batch_size=5000, columns=["item_id", "content", "item_features"]):
            bt = batch.to_pandas()
            bt = bt[bt["item_id"].isin(wanted)]
            for row in bt.itertuples(index=False):
                item = {"item_content": _s(row.content), "item_features": _s(row.item_features),
                        "interactors": ""}
                item_rows.append({
                    "item_id": row.item_id, "slug": slug,
                    "emb_text": F.item_text_for_embedding(item),
                    "num": np.asarray(F.item_numeric(item), dtype=np.float32),
                    "content_crc": zlib.crc32(item["item_content"].encode("utf-8", "ignore")),
                })
        s = s[s["subject_id"].isin(set(r["subject_id"]))].copy()
        for f in SUBJECT_FIELDS:
            s[f] = s[f].map(_s)
        s["slug"] = slug
        subj_frames.append(s[["subject_id", "display_name", "slug"] + SUBJECT_FIELDS])
        r = r.assign(slug=slug, y=r["response"].astype(np.int8), interactors=r["interactors"].map(_s))
        resp_frames.append(r[["slug", "subject_id", "item_id", "trial", "interactors", "y"]])
        rec.update(n_resp=len(r), n_subj=r["subject_id"].nunique(), n_items=r["item_id"].nunique(),
                   mean_y=float(r["y"].mean()))
        catalog.append(rec)
        print(f"{slug:36s} resp={len(r):>8d} subj={rec['n_subj']:>4d} items={rec['n_items']:>6d} "
              f"mean={rec['mean_y']:.3f}", flush=True)

    pd.DataFrame(catalog).to_parquet(os.path.join(out, "catalog.parquet"))
    subj = pd.concat(subj_frames, ignore_index=True).drop_duplicates("subject_id")
    subj.to_parquet(os.path.join(out, "subjects.parquet"))
    items = pd.DataFrame(item_rows).drop_duplicates("item_id")
    num = np.stack(items["num"].to_numpy())
    items = items.drop(columns=["num"])
    for j, name in enumerate(F.ITEM_NUMERIC_NAMES):
        items[name] = num[:, j]
    items.to_parquet(os.path.join(out, "items.parquet"))
    resp = pd.concat(resp_frames, ignore_index=True)
    resp.to_parquet(os.path.join(out, "responses.parquet"))
    print("benchmarks", resp["slug"].nunique(), "subjects", len(subj),
          "items", len(items), "responses", len(resp))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
