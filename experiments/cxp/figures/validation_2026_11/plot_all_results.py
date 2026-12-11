#!/usr/bin/env python
"""Combined results figure: every method, both arms, all six datasets.

Builds one long table from three sources already in this directory
  cxp_baselines_percelltype_agg.csv  TF-activity space (CxP model + 5 baselines)
  internal_all90_allfeature.csv      gene arms, Parse held-out donors
  external_all_per_celltype_v2.csv   gene arms + CxP model, 5 external datasets
and renders figure_all_results.png: 6 dataset rows x 3 metric columns, 13
method-by-space rows, one point per cell type, bar = median.

External rows are filtered to n_ctrl >= 50. The matched training lookup is excluded from this figure at the user's request.
Outputs: all_results_cxp_and_gene.csv, all_results_cxp_and_gene_summary.csv,
         figure_all_results.png
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/.cache/mpl")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

A   = pd.read_csv("cxp_baselines_percelltype_agg.csv")
INT = pd.read_csv("internal_all90_allfeature.csv")
EXT = pd.read_csv("external_all_per_celltype_v2.csv")
DSMAP = {"kang": "Kang GSE96583", "gse178429": "GSE178429", "gse205095": "GSE205095",
         "gse289019": "GSE289019", "gse233917": "GSE233917"}
METHOD_ORDER = ["model", "additive", "cytokine mean", "cell-type mean"]
SPACE_ORDER = ["TF activity 666", "gene top-666", "gene 2,000"]
rows = []
ren = {"CxP model": "model", "additive": "additive",
       "cytokine mean": "cytokine mean", "cell-type mean": "cell-type mean"}
for _, r in A.iterrows():
    if r.method in ren:
        rows.append(dict(dataset=r.dataset, space="TF activity 666", method=ren[r.method],
                         cell_type=r.cell_type, sign_all=r.sign_agree_top100pct,
                         pearson=r.pearson_delta, spearman=r.spearman_delta))
gi = {"gene_top666": "gene top-666", "gene_2000": "gene 2,000"}
gm = {"MODEL_Xstate": "model", "additive": "additive",
      "cytokine_mean": "cytokine mean", "celltype_mean": "cell-type mean"}
for _, r in INT.iterrows():
    sp, me = r.key.split("|")
    if sp in gi:
        rows.append(dict(dataset="internal_ALL90", space=gi[sp], method=gm[me], cell_type=r.cell_type,
                         sign_all=r.sign_all, pearson=r.pearson_delta, spearman=r.spearman_delta))
em = {f"STATE {p} genes - {b}": (s, m)
      for p, s in [("top-666", "gene top-666"), ("2,000", "gene 2,000")]
      for b, m in [("model", "model"), ("additive", "additive"),
                   ("cytokine mean", "cytokine mean"), ("cell-type mean", "cell-type mean")]}
for _, r in EXT[EXT.n_ctrl >= 50].iterrows():
    if r.method in em:
        sp, me = em[r.method]
        rows.append(dict(dataset=DSMAP[r.dataset], space=sp, method=me, cell_type=r.cell_type,
                         sign_all=r.sign_all, pearson=r.pearson, spearman=r.spearman))
L = pd.DataFrame(rows)
L.to_csv("all_results_cxp_and_gene.csv", index=False)
SUM = L.groupby(["dataset", "method", "space"])[["sign_all", "pearson", "spearman"]].median().reset_index()
SUM.to_csv("all_results_cxp_and_gene_summary.csv", index=False)

SHORT = {"TF activity 666": "TF 666", "gene top-666": "gene 666", "gene 2,000": "gene 2k"}
CMAP = {("TF activity 666", "model"): "#1b4f9c", ("TF activity 666", "b"): "#8aa9cc",
        ("gene top-666", "model"): "#a93226", ("gene top-666", "b"): "#d9958f",
        ("gene 2,000", "model"): "#4f4f4f", ("gene 2,000", "b"): "#b0b0b0"}
slots, y, lab = [], 0.0, []
for k, me in enumerate(METHOD_ORDER):
    for s in [s for s in SPACE_ORDER if len(L[(L.method == me) & (L.space == s)])]:
        slots.append((me, s, y)); lab.append(f"{me} \u00b7 {SHORT[s]}"); y += 1
    if k < len(METHOD_ORDER) - 1: y += 0.6
YMAX = y - 0.6
DSR = [("internal_ALL90", "Parse atlas \u00b7 held-out donors \u00b7 90 cytokines"),
       ("Kang GSE96583", "Kang GSE96583 \u00b7 IFN-\u03b2"), ("GSE178429", "GSE178429 \u00b7 IFN-\u03b3"),
       ("GSE205095", "GSE205095 \u00b7 TNF-\u03b1"), ("GSE289019", "GSE289019 \u00b7 TNF-\u03b1"),
       ("GSE233917", "GSE233917 \u00b7 IL-11")]
MCOLS = [("sign_all", "Sign agreement (all features)"), ("pearson", "Pearson \u0394"), ("spearman", "Spearman \u0394")]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(7)
fig, axes = plt.subplots(len(DSR), 3, figsize=(7.6, 9.6), sharey=True)
for di, (ds, dlab) in enumerate(DSR):
    for mi, (mcol, mlab) in enumerate(MCOLS):
        ax = axes[di][mi]
        ax.axvline(0.5 if mcol == "sign_all" else 0.0, color="#c4c4c4", lw=0.7,
                   ls=(0, (3, 2)) if mcol == "sign_all" else "-", zorder=1)
        for me, sp, yy in slots:
            v = L[(L.dataset == ds) & (L.method == me) & (L.space == sp)][mcol].dropna().to_numpy()
            cc = CMAP[(sp, "model" if me == "model" else "b")]; yv = YMAX - yy
            ax.scatter(v, np.full(len(v), yv) + rng.uniform(-0.19, 0.19, len(v)), s=6,
                       color=cc, alpha=0.6, linewidths=0, zorder=3)
            if len(v):
                ax.plot([np.median(v)] * 2, [yv - 0.34, yv + 0.34], color=cc, lw=2.0, zorder=5)
        ax.set_yticks([YMAX - s[2] for s in slots]); ax.set_yticklabels(lab, fontsize=5.1)
        ax.set_ylim(-0.8, YMAX + 0.8); ax.margins(x=0.07); ax.tick_params(axis="x", labelsize=5.2)
        if di == 0: ax.set_title(mlab, loc="left", pad=4, fontsize=6.4)
    axes[di][0].text(-0.60, 1.16, "abcdef"[di], transform=axes[di][0].transAxes,
                     ha="left", va="bottom", fontsize=10, fontweight="bold")
    axes[di][0].text(-0.47, 1.165, dlab, transform=axes[di][0].transAxes, ha="left",
                     va="bottom", fontsize=6.6, color="#111111")
fig.text(0.995, 0.995,
         "one point per cell type \u00b7 bar = median \u00b7 external filtered to \u2265 50 control cells \u00b7 "
         "all baselines fitted on Parse training donors",
         fontsize=5.0, color="#8a8a8a", ha="right", va="top", linespacing=1.5)
fig.subplots_adjust(left=0.215, right=0.985, top=0.918, bottom=0.035, hspace=0.56, wspace=0.10)
fig.savefig("figure_all_results.png", dpi=300)
print("rows", len(L), "| wrote figure_all_results.png")
