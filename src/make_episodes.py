"""Sample simulator episodes: 150 development (seed 1) and 200 validation (seed 2).

Usage: python make_episodes.py <data dir>
"""
import os
import pickle
import sys

from simulate import make_episodes

data = sys.argv[1]
pickle.dump(make_episodes(data, n=150, seed=1), open(os.path.join(data, "work", "eps_dev.pkl"), "wb"))
pickle.dump(make_episodes(data, n=200, seed=2), open(os.path.join(data, "work", "eps_val.pkl"), "wb"))
print("episodes written")
