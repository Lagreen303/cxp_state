#!/usr/bin/env python
"""Corrected external calibration figure (post D6 fix). Panel b (before/after the
D6 fix) was dropped as redundant for publication; the before/after is in the report.

Reads external_drf.csv (current), external_calibration.csv (current) and
external_calibration.csv.pre_d6 (the backup taken before the D6 anchoring fix), so the
before/after panel is reproducible. Writes figure_external_calibration.png.
"""
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
V = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
TF, ALARM, META_GREY = "#1b4f9c", "#b8860b", "#8a8a8a"
mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
MET = ["MSE","MAE","WMSE","WMAE","R2_dCtrl","WeightedR2_dCtrl","Pearson_dCtrl",
       "SignAgree_all","SignAgree_top10"]
LAB = ["MSE","MAE","WMSE","WMAE","R$^2$ delta","weighted R$^2$ delta","Pearson delta",
       "sign, all","sign, top 10%"]
DS  = ["Kang GSE96583","GSE178429","GSE205095","GSE233917","GSE289019"]
KEY = ["dataset","cytokine","cell_type","predictor"]
ed  = pd.read_csv(f"{V}/external_drf.csv")
ec  = pd.read_csv(f"{V}/external_calibration.csv")
pre = pd.read_csv(f"{V}/external_calibration.csv.pre_d6")
H    = ed.groupby("dataset")[[f"DRF_{m}" for m in MET]].mean().reindex(DS)
nsig = ed.groupby("dataset").n_sig.median().reindex(DS)
piv  = ec.pivot_table(index="dataset", columns="predictor", values="SignAgree_all")
cmp_ = pre.merge(ec, on=KEY, suffixes=("_old","_new"))
cxo  = cmp_[cmp_.predictor=="CxP model"].groupby("dataset").SignAgree_all_old.mean().reindex(DS)
cxn  = piv["CxP model"].reindex(DS)

fig = plt.figure(figsize=(11.6, 4.3))
gs = GridSpec(1, 2, figure=fig, width_ratios=[1.35, 1], wspace=0.42,
              left=0.115, right=0.985, top=0.855, bottom=0.30)
ax = fig.add_subplot(gs[0])
im = ax.imshow(H.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(MET))); ax.set_xticklabels(LAB, rotation=45, ha="right", fontsize=7)
ax.set_yticks(range(len(DS)))
ax.set_yticklabels([f"{d.replace(' GSE96583','')} ({int(nsig[d])})" for d in DS], fontsize=7.5)
for i in range(len(DS)):
    for j in range(len(MET)):
        v = H.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3,
                color="white" if v < 0.6 else "black")
ax.set_title("All nine metrics now exist on every external dataset", fontsize=9, pad=7)
cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
cb.set_label("dynamic range fraction", fontsize=7.5); cb.ax.tick_params(labelsize=6.5)

axc = fig.add_subplot(gs[1]); w = 0.19
BL = ["cytokine mean","additive","matched training lookup"]
yy = np.arange(len(DS))
axc.barh(yy - 1.5*w, piv["CxP model"].reindex(DS).values, height=w, color=TF, label="CxP model")
for k, (b, cc) in enumerate(zip(BL, ["#6e6e6e","#9a9a9a","#c4c4c4"])):
    axc.barh(yy + (k-0.5)*w, piv[b].reindex(DS).values, height=w, color=cc, label=b)
axc.axvline(0.5, color=META_GREY, lw=0.9, ls="--")
axc.set_yticks(yy); axc.set_yticklabels([d.replace(" GSE96583","") for d in DS], fontsize=7.5)
axc.invert_yaxis(); axc.set_xlim(0.42, 0.68)
axc.set_xlabel("sign agreement, all 666 regulons", fontsize=8)
axc.set_title("CxP leads only where every predictor is near chance", fontsize=9, pad=7)
axc.legend(frameon=False, fontsize=6.6, loc="lower right", bbox_to_anchor=(1.0, 0.0),
           handletextpad=0.4, labelspacing=0.28, borderaxespad=0.3)
for a, l in zip([ax, axc], "ab"):
    a.text(-0.02, 1.06, l, transform=a.transAxes, fontsize=12, fontweight="bold",
           ha="right", va="bottom")
fig.savefig(f"{V}/figure_external_calibration.png", dpi=300)
print("wrote figure_external_calibration.png", flush=True)
