"""Build ZIPs that differ only in adapt_config.json, for controlled comparison on the platform.

Usage: python tools/build_variants.py   (edit VARIANTS; results are logged in results/submissions.md)
"""
import hashlib, json, os, subprocess, sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CFG = os.path.join(ROOT, "submission", "artifacts", "adapt_config.json")
V1 = json.load(open(os.path.join(ROOT, "data", "v1", "work", "final_scales.json")))
V2 = json.load(open(os.path.join(ROOT, "data", "v1", "work", "v2_scales.json")))
VARIANTS = {"f1bm10": dict(V1, prior_b=-1.0), "f2bm05": dict(V1, prior_b=-0.5), "f3tag": dict(V1, tag=0.9),
            "f4centre": dict(V1, centre_k=0.5, ell=0.8), "f5var": dict(V1, var_scale=0.7), "f6a18": dict(V1, prior_a=1.8)}
original = open(CFG).read()
try:
    for name, cfg in VARIANTS.items():
        json.dump(cfg, open(CFG, "w"), indent=1)
        out = os.path.join(ROOT, "dist", f"paiec_{name}.zip")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_submission.py"), "--out", out], capture_output=True, text=True)
        print(name, r.returncode, r.stdout.strip().splitlines()[-1][:60], hashlib.sha256(open(out, "rb").read()).hexdigest(), json.dumps(cfg))
        subprocess.run(["split", "-b", "7300000", out, out + ".part_"], check=True)
finally:
    open(CFG, "w").write(original)
