#!/usr/bin/env python
"""External Pearson and Spearman across the three feature spaces, models and baselines.

Scale-free metrics only: raw error metrics (WMSE etc.) are not comparable across spaces
because TF activity units and log-expression units differ. The calibrated error metrics
exist externally in TF space only - see figure_external_all_metrics.png.

Source: all_results_cxp_and_gene_summary.csv, where TF activity, gene top-666 and
gene 2,000 are computed by the SAME chain, and the model's delta is pred_treated -
pred_control (so it does not carry the D6 anchoring defect; verified against the
D6-corrected calibration values).
Writes figure_external_spaces_corr.png.
"""
import numpy as np, pandas as pd
import matplotlib as mpl; mpl.use("Agg")
import matplotlib.pyplot as plt
V = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
META_GREY = "#8a8a8a"
mpl.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(f"{V}/all_results_cxp_and_gene_summary.csv")
S = S[S.dataset != "internal_ALL90"]
SPACES = ["TF activity 666", "gene top-666", "gene 2,000"]
SPCOL  = {"TF activity 666": "#1b4f9c", "gene top-666": "#a93226", "gene 2,000": "#e08b80"}
MODLAB = {"TF activity 666": "CxP model", "gene top-666": "gene model, top-666",
          "gene 2,000": "gene model, 2,000 HVG"}
METH = ["model", "cytokine mean", "additive", "cell-type mean"]
MCOL = {"cytokine mean": "#6e6e6e", "additive": "#9a9a9a", "cell-type mean": "#c4c4c4"}
DS = ["Kang GSE96583","GSE178429","GSE205095","GSE233917","GSE289019"]
yy, w = np.arange(len(DS)), 0.19
METRICS = [("pearson", "Pearson of delta vs observed delta"),
           ("spearman", "Spearman of delta vs observed delta")]
fig, axs = plt.subplots(2, 3, figsize=(13.2, 7.4), sharex="row")
for ri, (mt, mlab) in enumerate(METRICS):
    lo = min(S[mt].min(), 0) - 0.06; hi = S[mt].max() + 0.06
    for ci, sp in enumerate(SPACES):
        ax = axs[ri, ci]
        g = S[S.space == sp].pivot_table(index="dataset", columns="method", values=mt).reindex(DS)
        for k, m in enumerate(METH):
            ax.barh(yy + (k - 1.5) * w, g[m].values, height=w,
                    color=SPCOL[sp] if m == "model" else MCOL[m],
                    label=(MODLAB[sp] if m == "model" else (m if (ri == 0 and ci == 0) else None)),
                    zorder=3 if m == "model" else 2)
        ax.axvline(0, color=META_GREY, lw=0.95, zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(len(DS) - 0.5, -0.5)
        ax.set_yticks(yy)
        ax.set_yticklabels([d.replace(" GSE96583","") for d in DS] if ci == 0 else [], fontsize=8)
        ax.tick_params(labelsize=7.6); ax.set_xlabel(mlab, fontsize=8.5)
        if ri == 0: ax.set_title(sp, fontsize=9.5, pad=7)
    axs[ri, 0].set_ylabel(mlab.split(" of ")[0], fontsize=9.5, labelpad=26)
h, l = [], []
for ax in axs.ravel():
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        if ll not in l: h.append(hh); l.append(ll)
order = [l.index(MODLAB[s]) for s in SPACES] + [l.index(m) for m in METH[1:]]
fig.legend([h[i] for i in order], [l[i] for i in order], frameon=False, fontsize=7.8,
           loc="lower center", ncol=6, bbox_to_anchor=(0.54, -0.008), handletextpad=0.5, columnspacing=1.5)
fig.text(0.013, 0.99, "External agreement of predicted with observed response, by feature space",
         fontsize=10.5, va="top")
fig.text(0.013, 0.962, "solid line = zero; higher is better. Scale-free metrics only \u2014 raw error "
         "metrics are not comparable across spaces", fontsize=7.8, color=META_GREY, va="top")
for a, lt in zip(axs.ravel(), "abcdef"):
    a.text(-0.02, 1.06, lt, transform=a.transAxes, fontsize=12, fontweight="bold", ha="right", va="bottom")
fig.subplots_adjust(left=0.115, right=0.99, top=0.885, bottom=0.145, wspace=0.10, hspace=0.42)
fig.savefig(f"{V}/figure_external_spaces_corr.png", dpi=300)
print("wrote figure_external_spaces_corr.png", flush=True)
