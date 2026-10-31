"""Hashed item_features tag vectors for every item (row order of items.parquet).

emb_text ends with "\\n" + item_features[:500] when an item has features, and training
items carry no interactors there, so the tags can be read back from its last line.
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "submission")
from paiec_rt import features as F

items = pd.read_parquet("data/v1/items.parquet", columns=["emb_text", "i_log_feat_len"])
T = np.zeros((len(items), F.TOKEN_DIM), dtype=np.float32)
n_tok = np.zeros(len(items), dtype=int)
for r, (txt, nk) in enumerate(zip(items["emb_text"], items["i_log_feat_len"])):
    if nk > 0:
        last = txt.rsplit("\n", 1)[-1]
        T[r] = F.token_vector(last)
        n_tok[r] = len(F.feature_tokens(last))
np.save("data/v1/work/tags.npy", T)
print("items", len(items), "with feat keys", float((items["i_log_feat_len"] > 0).mean()), "with tags", float((n_tok > 0).mean()),
      "mean tags among tagged", float(n_tok[n_tok > 0].mean()))
