"""Build the Codabench submission ZIP and run the official checks.

Copies model.py, labeling.py, paiec_rt/ and the runtime artifacts into a clean
staging directory (no caches, no training code), zips its contents at the ZIP
root, then runs the official baseline's check_submission_zip.py on it.

Usage: python build_submission.py [--out dist/paiec_glmm_gp.zip] [--baseline-repo PATH]
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
SUB = os.path.join(ROOT, "submission")
RUNTIME_ARTIFACTS = ["abilities.json", "text_models.npz", "gbdt.json", "gbdt_within.json",
                     "calibration.json", "adapt_config.json", "potion/embeddings.npy", "potion/vocab.txt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dist", "paiec_glmm_gp.zip"))
    ap.add_argument("--baseline-repo", default=os.path.join(ROOT, "..", "external", "paiec_baseline"))
    args = ap.parse_args()
    stage = os.path.join(ROOT, "dist", "stage")
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(os.path.join(stage, "paiec_rt"))
    os.makedirs(os.path.join(stage, "artifacts", "potion"))
    for f in ("model.py", "labeling.py"):
        if os.path.exists(os.path.join(SUB, f)):  # no labeling.py -> platform random acquisition
            shutil.copy2(os.path.join(SUB, f), os.path.join(stage, f))
    for f in sorted(os.listdir(os.path.join(SUB, "paiec_rt"))):
        if f.endswith(".py"):
            shutil.copy2(os.path.join(SUB, "paiec_rt", f), os.path.join(stage, "paiec_rt", f))
    for f in RUNTIME_ARTIFACTS:
        shutil.copy2(os.path.join(SUB, "artifacts", f), os.path.join(stage, "artifacts", f))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if os.path.exists(args.out):
        os.remove(args.out)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, _, files in os.walk(stage):
            for f in sorted(files):
                full = os.path.join(dirpath, f)
                z.write(full, os.path.relpath(full, stage))
    digest = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, sha256 {digest[:16]}...)")
    for name in zipfile.ZipFile(args.out).namelist():
        print("  ", name)
    check = os.path.join(args.baseline_repo, "check_submission_zip.py")
    r = subprocess.run([sys.executable, check, args.out], capture_output=True, text=True)
    print(r.stdout.strip(), r.stderr.strip())
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
