"""Embed every training item with a given static-embedding directory.
Usage: python embed_items.py <items.parquet> <potion dir> <out.npy>"""
import sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import train

if __name__ == "__main__":
    items = pd.read_parquet(sys.argv[1], columns=["emb_text"])
    t0 = time.time()
    with Pool(14, initializer=train._emb_init, initargs=(sys.argv[2],)) as pool:
        E = np.stack(pool.map(train._emb_one, items["emb_text"].tolist(), chunksize=200))
    np.save(sys.argv[3], E.astype(np.float32))
    print("embedded", E.shape, round(time.time() - t0), "s")
