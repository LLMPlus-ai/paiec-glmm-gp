# PAIEC 2026: Hierarchical Bayesian test-time adaptation with Gaussian-process item effects

Submission code for the [NeurIPS 2026 Predictive AI Evaluation Competition](https://aims.stanford.edu/competition/).
`predict([subject, item], labeled)` returns P(correct) for an AI subject on an item from an
unseen benchmark, before and after a few outcomes are revealed.

**Method in one paragraph.** A conservative zero-label prior comes from a hierarchical Rasch model
fitted on the public Measurement Data Bank (model, model + reasoning effort, and full configuration
abilities) and two LightGBM models over subject metadata and item-text features: absolute success,
and *within-benchmark* deviation. Static Model2Vec embeddings are computed in numpy. At test time
a logistic GLMM is fitted to **all** revealed labels in `labeled`. It has a benchmark offset (shared
across subjects), subject–benchmark and subject offsets, and a Gaussian-process item effect over text
embeddings and `item_features` tags (shared across subjects, correlated across related items). The Laplace posterior
predictive with the probit approximation gives calibrated probabilities. Hyperparameters were
chosen with a simulator that replays the official streaming protocol on held-out training benchmarks,
except for one global prior offset, which was chosen from aggregate formative scores because
the private pool's success rates appear to differ from the public data.

Validation numbers for every method are in `results/experiments.json`. Formative runs are in
`results/platform_runs.txt` and `results/submissions.md`; single runs vary by about 0.02, so compare
configurations with `tools/analyze_platform.py`, not by their best score.

**Selected submission:** Codabench 1023987, ZIP SHA-256 prefix `9e00588adb29`. `python tools/build_submission.py`
builds a ZIP with the same contents.

See `report/main.pdf` for the technical report.

## Layout

```
submission/            what goes into the Codabench ZIP (root = model.py, labeling.py)
  model.py             predict(input, labeled)   (no labeling.py: platform random acquisition)
  paiec_rt/            runtime package (numpy only)
    features.py        subject/item feature extraction shared with training
    textemb.py         WordPiece tokenizer + Model2Vec static embeddings in numpy
    gbdt.py            LightGBM JSON export + numpy tree evaluator
    zeroshot.py        zero-label prior
    adapt.py           GLMM with GP item effects (Newton + Laplace)
  artifacts/           fitted state (abilities, text models, forests, adaptation config, embeddings)
src/                   training and simulation
  build_data.py        consolidate measurement-db into competition-shaped tables
  irt.py, train.py     out-of-fold hierarchical Rasch, ridge text difficulty, PCA, features
  train_priors.py      LightGBM priors with a single CV-chosen round count
  prior_variants.py    out-of-fold base-rate / within-benchmark priors (analysis)
  simulate.py          protocol-faithful simulator of the streaming evaluation
  parsim.py            parallel episode evaluation for tuning
  build_tags.py, make_real_episodes.py   tag vectors and platform-composition episodes
  tune*.py             coordinate search of adaptation hyperparameters (dev episodes)
  experiments.py       validation table, ablations, robustness (val episodes)
  recheck_sim.py, tune_hard.py   simulator under low-success populations
  finalists.py         simulated validation of the configurations compared on the platform
tools/
  build_submission.py  stage + zip + run the official check_submission_zip.py
  local_eval.py        end-to-end run of a submission dir via the official AcquisitionHook
  check_consistency.py runtime features == training features
  smoke_direct.py      direct call of the runtime internals (no fallback)
  make_report_assets.py tables/figures/macros for the report
  analyze_platform.py  compares formative runs, adjusted for benchmark
  build_variants.py    config-only ZIPs for platform comparisons
experimental/
  labeling_uncertainty.py  evaluated acquisition policy (not submitted; did not beat random)
report/                NeurIPS-format technical report (LaTeX)
results/               logs and JSON outputs of every step
```

## Reproduce

Requirements: Python ≥ 3.10, and an approved Hugging Face account for the gated
`aims-foundations/measurement-db` dataset. Training uses `numpy pandas pyarrow scipy lightgbm
safetensors tokenizers matplotlib huggingface_hub`. The submission itself needs only `numpy`.

```bash
# 0. data (revision used in the report)
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("aims-foundations/measurement-db", repo_type="dataset",
    revision="54074453da7b9911be0f48e4c560be547bc84d21", local_dir="../external/measurement-db",
    allow_patterns=["*/formatted_tables/benchmarks.parquet", "*/formatted_tables/subjects.parquet",
                    "*/formatted_tables/responses.parquet", "*/formatted_tables/items.parquet"])
EOF
hf download minishlab/potion-base-8M --local-dir ../external/models/potion-base-8M
python src/export_potion.py ../external/models/potion-base-8M submission/artifacts/potion

# 1. tables, embeddings, out-of-fold abilities and text models
python src/build_data.py ../external/measurement-db data/v1
python src/train.py data/v1 submission/artifacts
# 2. priors (LightGBM, CV-chosen rounds), exported to JSON for the numpy runtime
python src/train_priors.py data/v1 submission/artifacts
# 3. simulation: episodes, tuning, validation experiments
python src/build_tags.py                  # hashed item_features tag vectors
python src/make_real_episodes.py          # episodes with the platform's observed composition
# data/v1/work/final_scales.json holds the first model's scales, written by hand:
# {"bench":1.75,"pair":0.8,"subject":0.15,"item":1.4,"rho":0.99,"ell":0.3,"prior_a":2.4,"prior_b":0.0,"pitem":0.0}
python src/tune_tags.py                   # writes tag_scales.json
python src/tune_centre.py                 # writes centre_scales.json
python src/tune4.py                       # writes v2_scales.json; paired comparison on validation episodes
# submission/artifacts/adapt_config.json is v2_scales.json with prior_b=-1.0, the one value
# chosen from formative runs (tools/analyze_platform.py); src/finalists.py simulates the finalists
python src/experiments.py data/v1/work data/v1/work/v2_scales.json results/experiments.json data/v1
# 4. package + official checks
python tools/build_submission.py          # dist/paiec_glmm_gp.zip
python tools/check_consistency.py submission ../external/measurement-db data/v1 200
python tools/local_eval.py dist/stage ../external/measurement-db data/v1 --episodes 2
```

All seeds are fixed. A full run takes under an hour on a laptop CPU.

## Disclosures

* **Training data:** only the public AI Measurement Data Bank (revision above). It is the
  official training resource and is covered by the competition's benchmark inventory.
* **Pretrained model:** Model2Vec `minishlab/potion-base-8M` (MIT), used frozen.
* **Runtime:** no network access and no external APIs.
* **Formative feedback:** used only in aggregate, to choose the global prior offset.
  No attempts to identify anonymous subjects or benchmarks, no label probing, no per-benchmark settings.
* **AI assistance:** developed with an LLM coding assistant. All results were
  produced by the code in this repository.

## License

Code: MIT. Data-derived artifacts in `submission/artifacts/` are derived from the Measurement
Data Bank (CC BY-SA 4.0 curation; upstream benchmark licenses apply). The Model2Vec vectors are
MIT-licensed.
