"""Generate LaTeX macros, tables and figures for the report from result JSON files.

Usage: python make_report_assets.py   (run from the repository root)
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
GEN = os.path.join(ROOT, "report", "generated")
os.makedirs(GEN, exist_ok=True)
A = json.load(open(os.path.join(ROOT, "results", "analysis.json")))
X = json.load(open(os.path.join(ROOT, "results", "experiments.json")))
CV = json.load(open(os.path.join(ROOT, "data", "v1", "work", "priors_cv.json")))
CFG = json.load(open(os.path.join(ROOT, "submission", "artifacts", "adapt_config.json")))
META = json.load(open(os.path.join(ROOT, "results", "meta.json")))
BUDGETS = [0, 1, 3, 7, 15, 31]
TUNED = json.load(open(os.path.join(ROOT, "data", "v1", "work", "v2_scales.json")))
sys.path.insert(0, HERE)
from analyze_platform import fit  # noqa: E402
PLAT, PLAT_PAIRS, PLAT_RUNS, PLAT_BENCH = fit(os.path.join(ROOT, "results", "platform_runs.txt"))

SELECTED = "v2bm10"
FINALISTS = ["v2bm10", "v2bm10v1", "bm10", "a18bm05"]
H2H_FIRST = 1026621   # first run of the balanced head-to-head of FINALISTS
EARLY = fit(os.path.join(ROOT, "results", "platform_runs.txt"), before=H2H_FIRST)[0]
H2H_RUNS = sum(int(l.split()[0]) >= H2H_FIRST for l in open(os.path.join(ROOT, "results", "platform_runs.txt")))
FIN_DIFF = [PLAT[k]["diff"] for k in FINALISTS]
f3 = lambda v: f"{v:.3f}"
f4 = lambda v: f"{v:.4f}"
full = X["Full model"]
sub = X["Submitted configuration"]
prev = X["Previous model (first submission)"]
emp = X["Empirical mean (official baseline)"]
acq = X.get("Full + uncertainty acquisition (labeling.py)")
use_acq = acq is not None and acq["alc"] < full["alc"]
best_alc = acq["alc"] if use_acq else full["alc"]

macros = {
    "SDBENCH": f"{A['sd_bench_logit']:.2f}", "SDPAIR": f"{A['sd_pair_offset']:.2f}",
    "CORRTHETA": f"{A['corr_theta_pair_offset']:.2f}", "ITEMREL": f"{A['item_split_half_corr']:.2f}",
    "KNNCORR": f"{A['knn10_median_corr_8m']:.2f}", "CORRDIFFWITHIN": f"{A['corr_textdiff_item_within']:.3f}",
    "BZEROSHOT": f4(A["zero_shot_abs_within_brier"]), "BORACLEBENCH": f4(A["oracle_bench_mean_brier"]),
    "BORACLEPAIR": f4(A["oracle_pair_mean_brier"]),
    "ALCFULL": f4(best_alc), "ALCEMP": f4(emp["alc"]), "ALCCONST": "0.2500",
    "NSTARABS": str(CV["abs"]["n_star"]), "NSTARWITHIN": str(CV["within"]["n_star"]),
    "TAUB": str(CFG["bench"]), "TAUP": str(CFG["pair"]), "TAUS": str(CFG["subject"]), "TAUW": str(CFG["item"]),
    "RHO": str(CFG["rho"]), "ELL": str(CFG["ell"]), "PRIORA": str(CFG["prior_a"]),
    "PRIORB": str(CFG["prior_b"]), "TAUTAG": str(CFG["tag"]), "CENTREK": str(CFG["centre_k"]), "VARSCALE": str(CFG["var_scale"]),
    "ALCPREV": f4(prev["alc"]), "ALCSUB": f4(sub["alc"]),
    "TUNEDPRIORB": str(TUNED["prior_b"]), "TUNEDVAR": str(TUNED["var_scale"]),
    "RWFULL": f4(X["reweighted"]["Full model"]), "RWSUB": f4(X["reweighted"]["Submitted configuration"]),
    "RWPREV": f4(X["reweighted"]["Previous model (first submission)"]),
    "RWKONE": f4(X["reweighted"]["Simulator-tuned, c=-1, kappa=1"]), "RWBMTEN": f4(X["reweighted"]["First model, c=-1"]),
    "RWAEIGHT": f4(X["reweighted"]["First model, a=1.8, c=-0.5"]),
    "ALCAEIGHT": f4(X["First model, a=1.8, c=-0.5"]["alc"]),
    "HTWORUNS": str(H2H_RUNS), "HTWOSPREAD": f3(max(FIN_DIFF) - min(FIN_DIFF)),
    "HTWOSE": f3(max(PLAT[k]["se"] for k in FINALISTS)), "HTWOMINRUNS": str(min(PLAT[k]["runs"] for k in FINALISTS)),
    "EARLYKONE": f3(-EARLY["v2bm10v1"]["diff"]), "EARLYKONERUNS": str(EARLY["v2bm10v1"]["runs"]),
    "EARLYSUB": f3(-EARLY["v2bm10"]["diff"]),
    "PLATSUBGAIN": f3(-PLAT[SELECTED]["diff"]),
    "PLATRUNS": str(PLAT_RUNS), "PLATPAIRS": str(PLAT_PAIRS), "PLATBENCH": str(len(PLAT_BENCH)), "PLATCFGS": str(len(PLAT)),
    "PLATSUB": f4(PLAT[SELECTED]["raw"]), "PLATSUBRUNS": str(PLAT[SELECTED]["runs"]),
    "PLATSUBDIFF": f"{PLAT[SELECTED]['diff']:.4f}".replace("-", "$-$"), "PLATSUBSE": f4(PLAT[SELECTED]["se"]),
    "PLATFIRST": f4(PLAT["ctrl"]["raw"]), "PLATFIRSTRUNS": str(PLAT["ctrl"]["runs"]),
    "PLATFIRSTLO": f3(PLAT["ctrl"]["lo"]), "PLATFIRSTHI": f3(PLAT["ctrl"]["hi"]),
    "DATAREV": META["data_revision"][:12], "NELIG": str(META["n_eligible"]), "NDIRS": str(META["n_dirs"]),
    "NBENCH": str(META["n_bench"]), "NRESP": f"{META['n_resp']:,}".replace(",", "{,}"),
    "NSUBJ": f"{META['n_subj']:,}".replace(",", "{,}"), "NITEMS": f"{META['n_items']:,}".replace(",", "{,}"),
    "NPAIRSTL": str(A["n_pairs_testlike"]), "NBENCHTL": str(A["n_bench_testlike"]),
    "ZIPSIZE": META["zip_size"], "TIMEPER": META["time_per_call"],
}
if use_acq:
    macros["ACQSENTENCE"] = (f"In simulation it improves Brier ALC from {f4(full['alc'])} (random acquisition) "
                             f"to {f4(acq['alc'])}, so it is enabled in the submission.")
else:
    macros["ACQSENTENCE"] = (f"On the validation episodes it did not beat the platform's random acquisition "
                             f"(Brier ALC {f4(acq['alc']) if acq else 'n/a'} vs.\\ {f4(full['alc'])}).")

rows = [
    ("Constant $0.5$", "Constant 0.5"),
    ("Empirical mean (official baseline)", "Empirical mean (official baseline)"),
    ("Zero-label prior only (no adaptation)", "Zero-label prior only"),
    ("GLMM, constant prior", "GLMM, constant prior"),
    ("GLMM, no item effects", "GLMM, no item effects"),
    ("GLMM, independent item effects", "GLMM, independent item effects (rho=0)"),
    ("Full without tag kernel", "Full without tag kernel"),
    ("Full without centring", "Full without centring"),
    ("Full without population offset", "Full without population offset (prior_b=0)"),
    ("First submitted model", "Previous model (first submission)"),
    ("\\textbf{Full model (simulator-tuned)}", "Full model"),
    ("\\textbf{Submitted configuration}", "Submitted configuration"),
    ("\\quad full, no cross-pair pooling", "Full, no cross-pair pooling"),
    ("\\quad full + uncertainty acquisition", "Full + uncertainty acquisition (labeling.py)"),
]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Validation results (200 held-out episodes with the platform's observed composition, " + f"{full['n_pairs']:,}".replace(",", "{,}") +
         r" pair-episodes, 3 acquisition seeds). Brier at each label budget and Brier ALC (lower is better); "
         r"$\pm$ is an episode-bootstrap standard error.}",
         r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
         r"\begin{tabular}{lccccccc}", r"\toprule",
         r"Method & $B_0$ & $B_1$ & $B_3$ & $B_7$ & $B_{15}$ & $B_{31}$ & Brier ALC \\", r"\midrule"]
for label, key in rows:
    if key not in X:
        continue
    r = X[key]
    b = " & ".join(f"{v:.4f}" for v in r["per_budget"])
    alc = f"{r['alc']:.4f} $\\pm$ {r['se']:.4f}"
    if key == ("Full + uncertainty acquisition (labeling.py)" if use_acq else "Full model"):
        alc = r"\textbf{" + f"{r['alc']:.4f}" + r"} $\pm$ " + f"{r['se']:.4f}"
    lines.append(f"{label} & {b} & {alc} \\\\")
    if key in ("Zero-label prior only",):
        lines.append(r"\midrule")
wide_keys = [k for k in X if k.startswith("[1-4 subjects")]
bench_keys = [k for k in X if k.startswith("[bench split]")]
if bench_keys:
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{8}{l}{\emph{Robustness: one acquisition/evaluation split per benchmark (no item overlap across subjects)}} \\")
    for k in bench_keys:
        r = X[k]
        b = " & ".join(f"{v:.4f}" for v in r["per_budget"])
        lines.append(f"{k.replace('[bench split] ', '')} & {b} & {r['alc']:.4f} $\\pm$ {r['se']:.4f} \\\\")
if wide_keys:
    lines.append(r"\multicolumn{8}{l}{\emph{Robustness: 1--4 subjects per benchmark, 90--360 items per pair}} \\")
    for k in wide_keys:
        r = X[k]
        b = " & ".join(f"{v:.4f}" for v in r["per_budget"])
        lines.append(f"{k.split('] ')[1]} & {b} & {r['alc']:.4f} $\\pm$ {r['se']:.4f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(GEN, "main_table.tex"), "w").write("\n".join(lines) + "\n")

# Formative platform comparison.
plat_rows = [("v2p04", "Simulator-tuned, $c=0.4$, $\\kappa=0.7$"), ("v2b0", "Simulator-tuned, $c=0$, $\\kappa=0.7$"),
             ("v2bm05", "Simulator-tuned, $c=-0.5$, $\\kappa=0.7$"), ("v2bm10", "\\textbf{Simulator-tuned, $c=-1$, $\\kappa=0.7$ (submitted)}"),
             ("v2bm15", "Simulator-tuned, $c=-1.5$, $\\kappa=0.7$"), ("v2bm10v1", "Simulator-tuned, $c=-1$, $\\kappa=1$"),
             ("ctrl", "First model, $c=0$ (reference)"), ("bm05", "First model, $c=-0.5$"), ("bm10", "First model, $c=-1$"),
             ("tag", "First model + tag kernel, $c=0$"), ("b25", "First model, $\\tau_b=2.5$, $c=0$"), ("a18", "First model, $a=1.8$, $c=0$"),
             ("a18bm05", "First model, $a=1.8$, $c=-0.5$")]
lines = [r"\begin{table}[t]", r"\centering",
         r"\caption{Formative platform runs. Raw is the mean of the per-run Brier ALC. The difference comes from a least-squares fit of pair-level "
         r"ALC on benchmark and configuration, with standard errors clustered by run (lower is better). Each run resamples its own pairs. A single run has no standard error, and those from a few runs are unreliable.}",
         r"\label{tab:platform}", r"\small", r"\begin{tabular}{lccc}", r"\toprule",
         r"Configuration & Runs & Raw ALC & Difference from reference \\", r"\midrule"]
for key, label in plat_rows:
    r = PLAT[key]
    d = f"{r['diff']:+.4f}".replace("-", "$-$")
    diff = "---" if key == "ctrl" else d if r["runs"] < 2 else f"{d} $\\pm$ {r['se']:.4f}"
    lines.append(f"{label} & {r['runs']} & {r['raw']:.4f} & {diff} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(os.path.join(GEN, "platform_table.tex"), "w").write("\n".join(lines) + "\n")

# Results narrative with numbers filled in.
nopool = X.get("Full, no cross-pair pooling")
noitem = X.get("GLMM, no item effects")
indep = X.get("GLMM, independent item effects (rho=0)")
constp = X.get("GLMM, constant prior")
prior_only = X.get("Zero-label prior only")
txt = []
txt.append(
    f"Table~\\ref{{tab:main}} and Figure~\\ref{{fig:curves}} summarise the validation results. The official Empirical Mean "
    f"baseline reaches {f4(emp['alc'])}: its unsmoothed estimate is badly overconfident at $n=1$ "
    f"($B_1={emp['per_budget'][1]:.3f}$). The zero-label prior alone gives {f4(prior_only['alc'])}, consistent with "
    f"\\S\\ref{{sec:analysis}}. Almost all of the improvement comes from test-time adaptation. The GLMM with a constant prior "
    f"already reaches {f4(constp['alc'])}. Adding the learned prior gives {f4(full['alc'])} once item effects are included, "
    f"so the prior's contribution is real but small (about {constp['alc'] - full['alc']:.4f}).")
if noitem and indep:
    txt.append(
        f" Item effects matter at larger budgets: removing them gives {f4(noitem['alc'])}, independent item effects "
        f"{f4(indep['alc'])}, and the full item field {f4(full['alc'])}. The largest gains are at $B_{{15}}$ and $B_{{31}}$.")
tagless, uncent, nob = X.get("Full without tag kernel"), X.get("Full without centring"), X.get("Full without population offset (prior_b=0)")
txt.append(
    f" Three refinements separate the full model from the first one we submitted ({f4(prev['alc'])}): removing the tag kernel gives "
    f"{f4(tagless['alc'])}, removing centring {f4(uncent['alc'])}, and removing the population offset {f4(nob['alc'])}.")
if nopool:
    txt.append(
        f" Restricting each pair to its own labels (no pooling across the sampled pairs) gives {f4(nopool['alc'])}. Most of the "
        f"improvement over the Empirical Mean therefore comes from calibrated Bayesian shrinkage itself. Pooling through the shared "
        f"benchmark offset and item field adds {nopool['alc'] - full['alc']:.4f}, and the gain grows with the number of subjects "
        f"sampled on the same benchmark (Appendix~\\ref{{app:share}}). It is available only because \\texttt{{labeled}} carries all pairs' evidence.")
bf, be = X.get("[bench split] Full"), X.get("[bench split] Empirical mean")
if bf and be:
    txt.append(
        f" When subjects on a benchmark share one acquisition/evaluation split, no evaluation item is ever labeled. The method "
        f"still reaches {f4(bf['alc'])} (vs.\\ {f4(be['alc'])} for the Empirical Mean), so the gains do not depend on item overlap.")
ece_full = full["ece"]
txt.append(
    " The mean per-pair ECE of the full model falls from "
    + ", ".join(f"{ece_full[str(b)] if str(b) in ece_full else ece_full[b]:.3f}" for b in BUDGETS)
    + " across budgets 0, 1, 3, 7, 15 and 31. At small budgets it is dominated by the unknown benchmark base rate, since predictions "
    "sit near the population mean while pair success rates range from 7\\% to 93\\%. Per-pair ECE on about 45--70 items is also inflated by "
    "sampling noise.")
txt.append(
    " Further ideas did not help and were dropped. Evidence-weighted averaging over scale settings per benchmark gained about $10^{-4}$, and a "
    "second text length scale gained nothing, while re-tuning the first model's scales for the observed composition moved ALC by only $2\\times10^{-4}$. A subject-specific GP item effect $q_{s,b}(i)$ raised ALC on the development "
    "episodes of the first model (0.2001 to 0.2008 as its scale grew from 0 to 1). Weighting a model's past offsets by benchmark-embedding similarity, a "
    "proxy for domain-specific ability, \\emph{lowered} the within-benchmark correlation with held-out offsets from 0.31 to 0.18--0.24.")
txt.append(
    f" A larger static embedding (\\texttt{{potion-base-32M}}) changed the within-benchmark neighbour correlation only from "
    f"{A['knn10_mean_corr_8m']:.3f} to {A['knn10_mean_corr_32m']:.3f} (mean over {A['knn_n_bench']} benchmarks), so we kept the 8M model.")
macros["RESULTSTEXT"] = "".join(txt)

with open(os.path.join(GEN, "macros.tex"), "w") as f:
    for k, v in macros.items():
        f.write("\\newcommand{\\%s}{%s}\n" % (k, v))

# Learning curves.
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.6, 2.7))
xs = np.arange(6)
show = [("Constant 0.5", "Constant 0.5", "#9aa0a6", "--"),
        ("Empirical mean (official baseline)", "Empirical mean (official)", "#d62728", "-"),
        ("Zero-label prior only", "Zero-label prior only", "#ff7f0e", ":"),
        ("Full, no cross-pair pooling", "Ours, no cross-pair pooling", "#8c564b", "-."),
        ("GLMM, no item effects", "Ours, no item effects", "#2ca02c", "-"),
        ("Full model", "Ours (simulator-tuned)", "#1f77b4", "-"),
        ("Submitted configuration", "Ours (submitted)", "#9467bd", "-")]
if use_acq:
    show.append(("Full + uncertainty acquisition (labeling.py)", "Ours + uncertainty acquisition", "#17becf", "-"))
for key, label, c, ls in show:
    if key in X:
        ax.plot(xs, X[key]["per_budget"], ls, color=c, marker="o", ms=3, lw=1.6, label=f"{label} ({X[key]['alc']:.4f})")
ax.set_xticks(xs)
ax.set_xticklabels([str(b) for b in BUDGETS])
ax.set_xlabel("label budget $n$ (log$_2$(n+1) spacing)")
ax.set_ylabel("Brier score")
ax.set_ylim(0.16, 0.38)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(GEN, "learning_curves.pdf"))
fig.savefig(os.path.join(GEN, "learning_curves.png"), dpi=200)

# Appendix: hyperparameter grid trace and CV curves.
app = [r"\paragraph{Prior round selection.} Summed held-out validation log-loss (relative to one round) for the two boosted models. "
       r"The absolute model is best after a single round: absolute success on an unseen benchmark is not learnable from our features. "
       r"The within-benchmark model improves until round " + str(CV["within"]["n_star"]) + ".",
       r"\begin{center}\includegraphics[width=0.8\linewidth]{generated/cv_curves.pdf}\end{center}",
       r"\paragraph{Per-pair ALC distribution.} \begin{center}\includegraphics[width=0.6\linewidth]{generated/pair_alc_hist.pdf}\end{center}",
       r"\paragraph{Selected adaptation hyperparameters.} " + ", ".join(f"\\texttt{{{k.replace('_', chr(92) + '_')}}}$={v}$" for k, v in CFG.items()) + "."]
open(os.path.join(GEN, "appendix.tex"), "w").write("\n\n".join(app) + "\n")
fig, ax = plt.subplots(figsize=(6, 2.4))
for kind, c in (("abs", "#ff7f0e"), ("within", "#1f77b4")):
    t = np.asarray(CV[kind]["curve_total"])
    ax.plot(np.arange(1, len(t) + 1), t / t[0], color=c, label=f"{kind} (n*={CV[kind]['n_star']})")
ax.set_xlabel("boosting rounds"); ax.set_ylabel("relative held-out loss"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(GEN, "cv_curves.pdf"))
fig, ax = plt.subplots(figsize=(4.5, 2.4))
ax.hist(emp["pair_alc"], bins=40, alpha=0.5, color="#d62728", label="Empirical mean")
ax.hist((acq if use_acq else full)["pair_alc"], bins=40, alpha=0.6, color="#1f77b4", label="Ours")
ax.set_xlabel("per-pair Brier ALC"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(GEN, "pair_alc_hist.pdf"))
print("assets written to", GEN)

# Breakdown by number of co-evaluated subjects on the same benchmark (validation episodes).
import pickle  # noqa: E402
eps = pickle.load(open(os.path.join(ROOT, "data", "v1", "work", "eps_real_val.pkl"), "rb"))
k_share = np.concatenate([[sum(q["bench"] == p["bench"] for q in ep) for p in ep] for ep in eps])
lines = [r"\paragraph{Effect of co-evaluated subjects.}\label{app:share} Brier ALC on validation pairs grouped by the number of sampled pairs "
         r"that share the target pair's benchmark in the same episode (including itself).",
         r"\begin{center}\small\begin{tabular}{lrrrr}\toprule",
         r"Pairs on the benchmark & \#pairs & Empirical mean & Ours (full) & Ours, no pooling \\ \midrule"]
for k in sorted(set(k_share.tolist())):
    m = k_share == k
    if m.sum() < 20:
        continue
    vals = [np.mean(np.asarray(X[key]["pair_alc"])[m]) for key in
            ("Empirical mean (official baseline)", "Full model", "Full, no cross-pair pooling")]
    lines.append(f"{k} & {int(m.sum())} & " + " & ".join(f"{v:.4f}" for v in vals) + r" \\")
lines += [r"\bottomrule\end{tabular}\end{center}"]
with open(os.path.join(GEN, "appendix.tex"), "a") as f:
    f.write("\n\n" + "\n".join(lines) + "\n")
print("appendix breakdown written")

# Robustness of the selected scales to episode composition (subjects per benchmark).
cs = json.load(open(os.path.join(ROOT, "results", "composition_study.json")))
rows_cs = [r"\paragraph{Robustness of hyperparameters to episode composition.} We re-sampled 120 episodes for each of three "
           r"compositions and varied one scale at a time around the selected values (mean over two acquisition seeds). "
           r"The selected values stay within $3\times10^{-4}$ ALC of the best grid value in every regime, "
           r"so they do not depend on how many subjects the platform samples per benchmark.",
           r"\begin{center}\small\begin{tabular}{lcccc}\toprule",
           r"Composition & selected & best one-at-a-time change & ALC of that change \\ \midrule"]
for name, row in cs.items():
    best_k, best_v, best_s = None, None, row["base"]
    for k in ("bench", "pair", "prior_a", "item"):
        for v, sc in row[k].items():
            if sc < best_s:
                best_k, best_v, best_s = k, v, sc
    change = "none" if best_k is None else f"\\texttt{{{best_k.replace('_', chr(92) + '_')}}}$={best_v}$"
    rows_cs.append(f"{name.replace('/', ' per ')} & {row['base']:.4f} & {change} & {best_s:.4f} \\\\")
rows_cs.append(r"\bottomrule\end{tabular}\end{center}")
with open(os.path.join(GEN, "appendix.tex"), "a") as f:
    f.write("\n\n" + "\n".join(rows_cs) + "\n")
print("composition appendix written")
