#!/usr/bin/env python
"""Cell-type lineage clustering and specificity concentration in the CxP representation.

Input : celltype_profile_correlation.csv, regulon_specificity.csv (regulon_specificity.py)
Output: figure_celltype_regulon_specificity.png

Panel a: average-linkage clustering of the 18 cell types on 1 - r between their
666-dimensional PBS control regulon profiles; tick labels coloured by compartment.
Panel b: how many of the 666 regulons peak in each cell type, against the uniform
expectation of 37.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/.cache/mpl")
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

C = pd.read_csv("celltype_profile_correlation.csv", index_col=0)
S = pd.read_csv("regulon_specificity.csv")
cts = list(C.index)
L = linkage(squareform(np.clip(1 - C.values, 0, None), checks=False), method="average")
order = dendrogram(L, labels=cts, no_plot=True)["ivl"]
Co = C.loc[order, order]
COMPC = {**{t: "#a93226" for t in ["CD14 Mono", "CD16 Mono", "cDC"]},
         **{t: "#1b4f9c" for t in ["CD4 Naive", "CD4 Memory", "Treg", "CD8 Naive", "CD8 Memory",
                                   "MAIT", "NKT", "NK", "NK CD56bright", "ILC"]},
         **{t: "#117a65" for t in ["B Naive", "B Intermediate_Memory", "Plasmablast"]},
         **{t: "#8e44ad" for t in ["HSPC", "pDC"]}}
SHORT = lambda t: t.replace("B Intermediate_Memory", "B Int. Memory")
plt.rcParams.update({"font.size": 8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9),
                         gridspec_kw=dict(width_ratios=[1.15, 1.0], wspace=0.46))
ax = axes[0]
im = ax.imshow(Co.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
lab = [SHORT(t) for t in order]
ax.set_xticks(range(len(order))); ax.set_xticklabels(lab, rotation=45, ha="right",
                                                     rotation_mode="anchor", fontsize=5.3)
ax.set_yticks(range(len(order))); ax.set_yticklabels(lab, fontsize=5.3)
for i, t in enumerate(order):
    ax.get_yticklabels()[i].set_color(COMPC[t]); ax.get_xticklabels()[i].set_color(COMPC[t])
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.03)
cb.set_label("Pearson r between cell-type\nregulon profiles", fontsize=5.6)
cb.ax.tick_params(labelsize=5.2)
ax.set_title("Cell types cluster by lineage", loc="left", pad=5, fontsize=6.8)
ax.text(-0.30, 1.04, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")
ax2 = axes[1]
vc = S.argmax_cell_type.value_counts().reindex(order[::-1]).fillna(0).astype(int)
ax2.barh(range(len(vc)), vc.values, color=[COMPC[t] for t in vc.index], height=0.72, zorder=3)
ax2.axvline(666 / 18, color="#555555", lw=0.9, ls=(0, (3, 2)), zorder=4)
ax2.text(666 / 18 + 4, 9.5, "uniform expectation (37)", fontsize=5.3, color="#555555",
         ha="left", va="center")
ax2.set_yticks(range(len(vc))); ax2.set_yticklabels([SHORT(t) for t in vc.index], fontsize=5.3)
for i, t in enumerate(vc.index): ax2.get_yticklabels()[i].set_color(COMPC[t])
ax2.set_xlabel("Regulons peaking in this cell type (of 666)")
ax2.set_ylim(-0.7, len(vc) - 0.3); ax2.tick_params(axis="x", labelsize=5.4)
ax2.set_title("Specificity is concentrated in myeloid, DC and progenitors",
              loc="left", pad=5, fontsize=6.8)
ax2.text(-0.30, 1.04, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold")
hand = [mpl.patches.Patch(facecolor=c, label=l) for l, c in
        [("myeloid", "#a93226"), ("T / NK / ILC", "#1b4f9c"),
         ("B / plasma", "#117a65"), ("HSPC, pDC", "#8e44ad")]]
ax2.legend(handles=hand, frameon=False, fontsize=5.4, loc="lower right",
           handlelength=0.9, handletextpad=0.5)
fig.text(0.995, 0.012, "PBS control cells \u00b7 Parse atlas training donors \u00b7 average-linkage on 1 \u2212 r",
         fontsize=5.2, color="#8a8a8a", ha="right", va="bottom")
fig.subplots_adjust(left=0.135, right=0.965, top=0.885, bottom=0.215)
fig.savefig("figure_celltype_regulon_specificity.png", dpi=300)
print("wrote figure_celltype_regulon_specificity.png")
