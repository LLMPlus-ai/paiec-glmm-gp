"""Episodes matching the composition seen on the platform: about nine pairs on about seven
benchmarks, one or two subjects per benchmark, 88-136 items per pair."""
import pickle, sys
sys.path.insert(0, "src")
import numpy as np
from simulate import make_episodes

KW = dict(subj_range=(1, 3), item_range=(88, 137))
if __name__ == "__main__":
    pickle.dump(make_episodes("data/v1", n=200, seed=11, **KW), open("data/v1/work/eps_real_dev.pkl", "wb"))
    pickle.dump(make_episodes("data/v1", n=200, seed=12, **KW), open("data/v1/work/eps_real_val.pkl", "wb"))
    e = pickle.load(open("data/v1/work/eps_real_dev.pkl", "rb"))
    print("pairs/ep", np.mean([len(x) for x in e]), "benches/ep", np.mean([len({p["bench"] for p in x}) for x in e]),
          "eval trials", np.mean([len(p["eval_y"]) for x in e for p in x]), "emb dim", e[0][0]["eval_emb"].shape)
