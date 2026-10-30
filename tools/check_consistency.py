"""Check that runtime features (submission/paiec_rt) equal the training features.

Rebuilds runtime-shaped subject/item dictionaries from the raw Measurement Data
Bank tables for a random sample of training responses, computes the feature
vector with the submission's ZeroShot class (final artifacts), and compares it
with the vectorised training construction (train.build_matrix) using the same
final abilities / text models.

Usage: python check_consistency.py SUBMISSION_DIR MEASUREMENT_DB DATA_DIR [n]
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sub_dir, mdb, data_dir = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
sys.path.insert(0, sub_dir)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from paiec_rt.zeroshot import FEATURE_NAMES, ZeroShot  # noqa: E402
import train  # noqa: E402

def _s(v):
    """Platform convention: strings, '' when missing (None / NaN)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return str(v)


art = os.path.join(sub_dir, "artifacts")
zs = ZeroShot(art)
subj, items, resp = train.load(data_dir)
E = np.load(os.path.join(data_dir, "work", "emb.npy"))
rows = pd.read_parquet(os.path.join(data_dir, "work", "rows.parquet"))
sample = rows.sample(n, random_state=3)
spec = json.load(open(os.path.join(art, "abilities.json")))
text = dict(np.load(os.path.join(art, "text_models.npz")))
X_train = train.build_matrix(sample, subj, items, E, spec, text)

S = subj.set_index("subject_id")
X_rt = []
for r in sample.itertuples(index=False):
    s = {f: S.loc[r.subject_id, f] for f in train.SUBJECT_FIELDS}
    it = pd.read_parquet(os.path.join(mdb, r.slug, "formatted_tables", "items.parquet"),
                         columns=["item_id", "content", "item_features"], filters=[("item_id", "==", r.item_id)])
    row = it.iloc[0]
    item = {"item_content": _s(row.content), "item_features": _s(row.item_features),
            "interactors": _s(r.interactors), "benchmark_id": "b"}
    X_rt.append(zs.feature_vector(s, item))
X_rt = np.asarray(X_rt)
diff = np.abs(np.nan_to_num(X_rt, nan=-999) - np.nan_to_num(X_train, nan=-999))
bad = diff.max(axis=0)
print("max |runtime - training| over", n, "rows:", float(diff.max()))
for name, v in sorted(zip(FEATURE_NAMES, bad), key=lambda t: -t[1])[:8]:
    print(f"  {name:22s} {v:.3g}")
raw_rt = np.array([zs.forest.raw_score(x[None])[0] for x in X_rt])
raw_tr = zs.forest.raw_score(X_train)
print("max |prior logit difference|:", float(np.abs(raw_rt - raw_tr).max()))
