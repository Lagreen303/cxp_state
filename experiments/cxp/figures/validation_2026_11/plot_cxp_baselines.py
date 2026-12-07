#!/usr/bin/env python
"""Render the CxP pathway-space baseline comparison figures.

Inputs : cxp_baselines_percelltype_agg.csv (from aggregate_cxp_baselines.py)
Outputs: figure_external_with_baselines.png, figure_internal_with_baselines.png
One point per cell type, bar = median over cell types. Every baseline is fitted
on internal TRAINING donors only (see fit_cxp_baselines.py).
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
A = pd.read_csv(f"{D}/cxp_baselines_percelltype_agg.csv")
MO = ["CxP model", "matched training lookup", "additive", "cytokine mean", "cell-type mean"]
COL = {"CxP model": "#1b4f9c", "matched training lookup": "#a93226", "additive": "#4f4f4f",
       "cytokine mean": "#7a7a7a", "cell-type mean": "#b0b0b0"}
METS = [("sign_agree_top100pct", "Sign agreement (all 666 regulons)"),
        ("pearson_delta", "Pearson \u0394"), ("spearman_delta", "Spearman \u0394")]
EXT = [("Kang GSE96583", "Kang \u00b7 IFN-\u03b2"), ("GSE178429", "GSE178429 \u00b7 IFN-\u03b3"),
       ("GSE205095", "GSE205095 \u00b7 TNF-\u03b1"), ("GSE289019", "GSE289019 \u00b7 TNF-\u03b1"),
       ("GSE233917", "GSE233917 \u00b7 IL-11")]
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})

def strip(ax, g, mcol):
    rng = np.random.default_rng(3)
    ax.axvline(0.5 if mcol.startswith("sign") else 0.0, color="#bbbbbb", lw=0.7,
               ls=(0, (3, 2)) if mcol.startswith("sign") else "-", zorder=1)
    for yi, m in enumerate(MO):
        v = g[g.method == m][mcol].dropna().to_numpy(); y = len(MO) - 1 - yi
        ax.scatter(v, np.full(len(v), y) + rng.uniform(-0.17, 0.17, len(v)), s=7,
                   color=COL[m], alpha=0.55, linewidths=0, zorder=3)
        if len(v):
            ax.plot([np.median(v)] * 2, [y - 0.33, y + 0.33], color=COL[m], lw=2.1, zorder=5)
    ax.set_yticks(range(len(MO))); ax.set_yticklabels(MO[::-1], fontsize=5.6)
    ax.set_ylim(-0.6, len(MO) - 0.4); ax.margins(x=0.08)
    ax.tick_params(axis="x", labelsize=5.4)

# --- external: 3 metrics x 5 datasets -------------------------------------
fig, axes = plt.subplots(3, 5, figsize=(8.9, 5.3), sharey=True, squeeze=False)
for mi, (mcol, mlab) in enumerate(METS):
    for di, (ds, lab) in enumerate(EXT):
        ax = axes[mi][di]; strip(ax, A[A.dataset == ds], mcol)
        if mi == 0:
            ax.set_title(lab, loc="left", pad=4, fontsize=6.2)
    axes[mi][0].text(0.0, 1.20, mlab, transform=axes[mi][0].transAxes,
                     ha="left", va="bottom", fontsize=6.4, color="#111111")
    axes[mi][0].text(-0.46, 1.20, "abc"[mi], transform=axes[mi][0].transAxes,
                     ha="left", va="bottom", fontsize=10, fontweight="bold")
fig.text(0.995, 0.985, "one point per cell type \u00b7 bar = median \u00b7 every baseline fitted on training donors only",
         fontsize=5.2, color=GREY, ha="right", va="bottom")
fig.subplots_adjust(left=0.165, right=0.985, top=0.875, bottom=0.055, hspace=0.62, wspace=0.10)
fig.savefig(f"{D}/figure_external_with_baselines.png", dpi=300)
plt.close(fig)

# --- internal ALL90 --------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.3), sharey=True)
for mi, (mcol, mlab) in enumerate(METS):
    ax = axes[mi]; strip(ax, A[A.dataset == "internal_ALL90"], mcol)
    ax.set_title(mlab, loc="left", pad=4, fontsize=6.4)
    ax.text(-0.46, 1.02, "abc"[mi], transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="bold")
fig.text(0.995, 0.985, "Parse atlas \u00b7 held-out donors \u00b7 90 cytokines \u00b7 one point per cell type \u00b7 bar = median",
         fontsize=5.2, color=GREY, ha="right", va="bottom")
fig.subplots_adjust(left=0.40, right=0.985, top=0.925, bottom=0.055, hspace=0.42)
fig.savefig(f"{D}/figure_internal_with_baselines.png", dpi=300)
print("wrote both figures")
