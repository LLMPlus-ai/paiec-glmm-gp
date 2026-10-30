"""Call the staged submission's internals directly (no fallback) on synthetic inputs."""
import sys, time, importlib.util, os
stage = sys.argv[1]
sys.path.insert(0, stage)
spec = importlib.util.spec_from_file_location("m", os.path.join(stage, "model.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
import numpy
print("python", sys.version.split()[0], "numpy", numpy.__version__)
S = {"normalized_name": "OpenAI GPT-5", "provider": "OpenAI", "release_date": "2025-08-07", "access_date": "2026-03-01",
     "harness": "OpenHands", "harness_version": "1.0", "reasoning_effort": "high", "subject_features_extra": ""}
S2 = dict(S, normalized_name="Anthropic Claude Opus 4.6", provider="Anthropic", release_date="2026-02-05")
items = [{"item_content": "Q%d: Solve for x: %d x + 3 = 11. Answer with a number." % (k, k + 1),
          "item_features": "", "interactors": "", "benchmark_id": "benchmark_abc"} for k in range(40)]
t = time.time()
zs, cfg = m._load()
print("load s", round(time.time() - t, 2))
labeled = [[[S, items[0]], 1], [[S2, items[1]], 0], [[S2, items[2]], 1], [[S, items[3]], 0]]
t = time.time()
post = m._posterior(zs, cfg, labeled)
from paiec_rt import features as F
ps = [post.predict(F.subject_key(S), "benchmark_abc", F.item_key(it), zs.embedding(it), m._prior(zs, cfg, S, it)) for it in items[4:]]
print("direct path ok; %d preds in %.3fs; range %.3f-%.3f" % (len(ps), time.time() - t, min(ps), max(ps)))
print("predict() budget0:", m.predict([S, items[5]], []), " with labels:", m.predict([S, items[5]], labeled))
print("unknown model:", m.predict([dict(S, normalized_name="Brand New Model X", provider="Nobody"), items[6]], labeled))
print("empty strings:", m.predict([{k: "" for k in S}, {"item_content": "", "item_features": "", "interactors": "", "benchmark_id": ""}], []))
spec = importlib.util.spec_from_file_location("l", os.path.join(stage, "labeling.py"))
l = importlib.util.module_from_spec(spec); spec.loader.exec_module(l)
ctx = {"subject_id": "s1", "benchmark_id": "b1", "labels_acquired": 0, "labels_remaining": 31, "max_labels": 31, "items_remaining": 60}
print("acq:", [l.acquisition_function([S, it], 0.5 + 0.01 * k, labeled, dict(ctx, items_remaining=60 - k)) for k, it in enumerate(items[:10])])
