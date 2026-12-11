#!/usr/bin/env python
"""Cross-space calibration figure: DRF for nine metrics x five external datasets
x three feature spaces (TF 666, gene 666 dimension-matched, gene full panel).

Inputs (in V = .../experiments/cxp/figures/validation_2026_11):
  external_drf.csv        TF activity space (666 regulons)
  external_drf_gene.csv   gene spaces (gene_666, gene_2000)
Outputs:
  external_drf_all_spaces.csv
  figure_external_drf_spaces.png
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt

V = os.path.dirname(os.path.abspath(__file__))
try:                      # figure-style helpers exist only in the analysis kernel
    apply_figure_style(sizes=(9, 8, 7))
    GREY = META_GREY
except NameError:
    mpl.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": False,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    GREY = "#6e6e6e"
    def panel_letter(ax, s):
        ax.text(-0.14, 1.12, s, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", ha="left")

MET9 = ["MSE", "MAE", "WMSE", "WMAE", "R2_dCtrl", "WeightedR2_dCtrl",
        "Pearson_dCtrl", "SignAgree_all", "SignAgree_top10"]
COLS = ["dataset", "space", "cell_type", "n_sig"] + [f"DRF_{m}" for m in MET9]

TD = pd.read_csv(os.path.join(V, "external_drf.csv")).assign(space="TF_666")
GD = pd.read_csv(os.path.join(V, "external_drf_gene.csv"))
DD = pd.concat([TD[COLS], GD[COLS]], ignore_index=True)
DD.to_csv(os.path.join(V, "external_drf_all_spaces.csv"), index=False)

SP  = ["TF_666", "gene_666", "gene_2000"]
SPL = {"TF_666": "TF activity, 666",
       "gene_666": "gene, 666 (dimension-matched)",
       "gene_2000": "gene, full panel"}
SPC = {"TF_666": "#1b4f9c", "gene_666": "#a93226", "gene_2000": "#e08b80"}
DS  = ["Kang GSE96583", "GSE178429", "GSE205095", "GSE233917", "GSE289019"]
TIT = {"MSE": "MSE", "MAE": "MAE", "WMSE": "WMSE", "WMAE": "WMAE",
       "R2_dCtrl": "R$^2$ delta", "WeightedR2_dCtrl": "weighted R$^2$ delta",
       "Pearson_dCtrl": "Pearson delta", "SignAgree_all": "sign agreement, all",
       "SignAgree_top10": "sign agreement, top 10%"}

M  = DD.groupby(["dataset", "space"])[[f"DRF_{m}" for m in MET9]].mean()
yy = np.arange(len(DS)); wb = 0.26
fig, axs = plt.subplots(3, 3, figsize=(14.0, 9.4))
for idx, m in enumerate(MET9):
    ax = axs[idx // 3, idx % 3]
    for si, sp in enumerate(SP):
        v = [M.loc[(d, sp), f"DRF_{m}"] if (d, sp) in M.index else np.nan for d in DS]
        ax.barh(yy + (si - 1) * wb, v, height=wb, color=SPC[sp],
                label=SPL[sp] if idx == 0 else None, zorder=2)
    ax.set_xlim(0, 1.0); ax.set_ylim(len(DS) - 0.5, -0.5)
    ax.set_yticks(yy)
    ax.set_yticklabels([d.replace(" GSE96583", "") for d in DS] if idx % 3 == 0 else [],
                       fontsize=7.8)
    ax.set_title(TIT[m], fontsize=9, pad=6); ax.tick_params(labelsize=7.2)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.6, loc="lower center", ncol=3,
           bbox_to_anchor=(0.54, -0.004), handletextpad=0.6, columnspacing=2.4)
fig.text(0.012, 0.99, "Dynamic range fraction on the five external datasets, by feature space",
         fontsize=11, va="top")
fig.text(0.012, 0.963,
         "DRF is normalised within each space by its own positive and negative controls, so it IS "
         "comparable across spaces; higher = the metric can tell a good prediction from a useless one.",
         fontsize=8, color=GREY, va="top")
for a, lt in zip(axs.ravel(), "abcdefghi"):
    panel_letter(a, lt)
fig.subplots_adjust(left=0.085, right=0.99, top=0.905, bottom=0.115,
                    wspace=0.14, hspace=0.34)
fig.savefig(os.path.join(V, "figure_external_drf_spaces.png"), dpi=300)
print("wrote figure_external_drf_spaces.png and external_drf_all_spaces.csv")

# dead-feature statistic: control-baseline all-feature sign agreement == fraction of
# features whose OBSERVED delta is exactly zero (sign(pred)=0 matches only sign(obs)=0)
TC = pd.read_csv(os.path.join(V, "external_calibration.csv")).assign(space="TF_666")
GC = pd.read_csv(os.path.join(V, "external_calibration_gene.csv"))
Z  = pd.concat([d[d.predictor == "control baseline"][["dataset", "space", "SignAgree_all"]]
                for d in (TC, GC)])
print(Z.pivot_table(index="dataset", columns="space", values="SignAgree_all").round(3))
