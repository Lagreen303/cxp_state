#!/usr/bin/env python
"""All nine calibrated metrics on the five external datasets, TF activity space.

Source: external_calibration.csv (post D6 fix). Gene space is NOT shown: the external
calibration framework has only ever been run in TF space - there are no gene baseline
fits and no external gene controls/DE - so a gene column would have to be computed, not
plotted. The scale-free cross-space comparison lives in figure_external_spaces*.png.
Writes figure_external_all_metrics.png.
"""
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
V = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
META_GREY = "#8a8a8a"
mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
MET9 = ["MSE","MAE","WMSE","WMAE","R2_dCtrl","WeightedR2_dCtrl","Pearson_dCtrl",
        "SignAgree_all","SignAgree_top10"]
TITLES = {"MSE":"MSE","MAE":"MAE","WMSE":"WMSE","WMAE":"WMAE","R2_dCtrl":"R$^2$ delta",
          "WeightedR2_dCtrl":"weighted R$^2$ delta","Pearson_dCtrl":"Pearson delta",
          "SignAgree_all":"sign agreement, all","SignAgree_top10":"sign agreement, top 10%"}
LOWER_BETTER = {"MSE","MAE","WMSE","WMAE"}
PRED = ["technical duplicate","interpolated duplicate","CxP model","matched training lookup",
        "cytokine mean","additive","cell-type mean","control baseline"]
PCOL = {"technical duplicate":"#117a65","interpolated duplicate":"#5aa897","CxP model":"#1b4f9c",
        "matched training lookup":"#6e6e6e","cytokine mean":"#8f8f8f","additive":"#ababab",
        "cell-type mean":"#c6c6c6","control baseline":"#111111"}
DS = ["Kang GSE96583","GSE178429","GSE205095","GSE233917","GSE289019"]
ecx = pd.read_csv(f"{V}/external_calibration.csv")
agg = ecx.groupby(["dataset","predictor"])[MET9].mean()
yy = np.arange(len(DS)); wb = 0.105
fig, axs = plt.subplots(3, 3, figsize=(14.6, 9.8))
for idx, m in enumerate(MET9):
    ax = axs[idx // 3, idx % 3]
    for pi, p in enumerate(PRED):
        v = agg.loc[[(d, p) for d in DS], m].values
        ax.barh(yy + (pi - (len(PRED)-1)/2) * wb, v, height=wb, color=PCOL[p],
                label=p if idx == 0 else None, zorder=3 if p == "CxP model" else 2,
                edgecolor="white" if p == "CxP model" else "none", linewidth=0.6)
    if m not in LOWER_BETTER:
        ax.axvline(0.5 if m.startswith("Sign") else 0.0, color=META_GREY, lw=0.9, ls="--", zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([d.replace(" GSE96583","") for d in DS] if idx % 3 == 0 else [], fontsize=7.8)
    ax.set_ylim(len(DS) - 0.5, -0.5)
    ax.set_title(TITLES[m] + ("   (lower better)" if m in LOWER_BETTER else "   (higher better)"),
                 fontsize=9, pad=6)
    ax.tick_params(labelsize=7.2); ax.margins(x=0.04)
# a zero-valued bar gets a visible stub so it does not read as absent
for idx, m in enumerate(MET9):
    ax = axs[idx // 3, idx % 3]
    lo, hi = ax.get_xlim(); stub = (hi - lo) * 0.004
    for pi, p in enumerate(PRED):
        for yi, val in zip(yy, agg.loc[[(d, p) for d in DS], m].values):
            if abs(val) < stub:
                ax.barh(yi + (pi - (len(PRED)-1)/2) * wb, stub, height=wb,
                        color=PCOL[p], zorder=4, linewidth=0)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=8.2, loc="lower center", ncol=4,
           bbox_to_anchor=(0.54, -0.004), handletextpad=0.5, columnspacing=1.8, labelspacing=0.5)
fig.text(0.012, 0.99, "All nine calibrated metrics on the five external datasets, TF activity space",
         fontsize=11, va="top")
fig.text(0.012, 0.963, "green bars bracket the achievable ceiling; black bar is the control floor; "
         "dashed line = chance. All axes linear.", fontsize=8, color=META_GREY, va="top")
for a, lt in zip(axs.ravel(), "abcdefghi"):
    a.text(-0.02, 1.06, lt, transform=a.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
fig.subplots_adjust(left=0.085, right=0.99, top=0.905, bottom=0.115, wspace=0.14, hspace=0.34)
fig.savefig(f"{V}/figure_external_all_metrics.png", dpi=300)
print("wrote figure_external_all_metrics.png", flush=True)
