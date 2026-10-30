"""Export Model2Vec vectors (float16 .npy) and the WordPiece vocabulary for the numpy runtime.

Usage: python export_potion.py <downloaded potion dir> <out dir>
"""
import json
import os
import sys

import numpy as np
from safetensors.numpy import load_file

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
vectors = load_file(os.path.join(src, "model.safetensors"))["embeddings"]
np.save(os.path.join(out, "embeddings.npy"), vectors.astype(np.float16))
vocab = json.load(open(os.path.join(src, "tokenizer.json")))["model"]["vocab"]
ordered = sorted(vocab.items(), key=lambda kv: kv[1])
assert [i for _, i in ordered] == list(range(len(ordered)))
with open(os.path.join(out, "vocab.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(k for k, _ in ordered) + "\n")
print("exported", vectors.shape, "to", out)
