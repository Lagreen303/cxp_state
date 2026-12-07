#!/usr/bin/env python
"""Render the three-panel regulon score distribution figure.

a : regulon activity delta (treated - control), atlas / external observed / predicted
b : control cells only, absolute regulon activity score
c : treated cells only, observed and predicted absolute score

Inputs : figure_regulon_spread.csv.gz    (from compute_regulon_spread.py)
         figure_regulon_absolute.csv.gz  (from compute_regulon_absolute.py)
Output : figure_regulon_spread.png
Every one of the 666 regulons is plotted as a point; bar = median, line = IQR.
Canonical-TF markers are deliberately NOT drawn on this figure.
"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
G = pd.read_csv(f"{D}/figure_regulon_spread.csv.gz")
AB = pd.read_csv(f"{D}/figure_regulon_absolute.csv.gz")
DSO = [("Kang GSE96583", "Kang \u00b7 IFN-\u03b2"), ("GSE178429", "GSE178429 \u00b7 IFN-\u03b3"),
       ("GSE205095", "GSE205095 \u00b7 TNF-\u03b1"), ("GSE289019", "GSE289019 \u00b7 TNF-\u03b1"),
       ("GSE233917", "GSE233917 \u00b7 IL-11")]
PAN = [("a", "\u0394  (treated \u2212 control)", G, "delta", "source",
        [("atlas", "atlas", "#4f4f4f"), ("external", "external observed", "#b2182b"),
         ("predicted", "predicted", "#1b4f9c")]),
       ("b", "control cells only", AB, "score", "panel",
        [("control_observed", "observed control", "#4f4f4f")]),
       ("c", "treated cells only", AB, "score", "panel",
        [("treated_observed", "observed treated", "#b2182b"),
         ("treated_predicted", "predicted treated", "#1b4f9c")])]
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(11)
fig, axes = plt.subplots(3, 5, figsize=(7.28, 7.2), sharex="row")
for pi, (letter, plab, src, vcol, kcol, series) in enumerate(PAN):
    for di, (ds, lab) in enumerate(DSO):
        ax = axes[pi, di]; g = src[src.dataset == ds]
        ax.axhline(0, color="#999999", lw=0.7, zorder=1)
        for si, (key, slab, cc) in enumerate(series):
            v = g[g[kcol] == key][vcol].to_numpy()
            ax.scatter(np.full(len(v), si) + rng.uniform(-0.26, 0.26, len(v)), v, s=1.5,
                       color=cc, alpha=0.20, linewidths=0, zorder=2, rasterized=True)
            q = np.nanpercentile(v, [25, 50, 75])
            ax.plot([si - 0.34, si + 0.34], [q[1]] * 2, color=cc, lw=2.0, zorder=5)
            ax.plot([si, si], [q[0], q[2]], color=cc, lw=1.0, zorder=4)
        ax.set_xticks(range(len(series)))
        ax.set_xticklabels([s[1] for s in series], rotation=36, ha="right",
                           rotation_mode="anchor", fontsize=5.0)
        ax.set_xlim(-0.7, len(series) - 0.3)
        if pi == 0:
            ax.set_title(lab, loc="left", pad=4, fontsize=6.2)
        if di > 0:
            ax.tick_params(axis="y", labelleft=False)
    keys = [s[0] for s in series]; sub = src[src[kcol].isin(keys)]
    lo = float(np.nanpercentile(sub[vcol], 0.3)); hi = float(np.nanpercentile(sub[vcol], 99.7))
    pad = 0.10 * (hi - lo)
    for di in range(5):
        axes[pi, di].set_ylim(lo - pad, hi + pad)
    axes[pi, 0].set_ylabel("Regulon activity \u0394" if letter == "a" else "Regulon activity score")
    axes[pi, 0].text(-0.42, 1.02, letter, transform=axes[pi, 0].transAxes, ha="left",
                     va="bottom", fontsize=10, fontweight="bold")
    axes[pi, 0].text(0.0, 1.17 if pi == 0 else 1.06, plab, transform=axes[pi, 0].transAxes,
                     ha="left", va="bottom", fontsize=6.6, color="#111111")
fig.text(0.985, 0.975, "every one of the 666 regulons \u00b7 bar = median, line = IQR",
         fontsize=5.4, color=GREY, ha="right", va="bottom")
fig.subplots_adjust(left=0.095, right=0.985, top=0.905, bottom=0.075, hspace=0.76, wspace=0.12)
fig.savefig(f"{D}/figure_regulon_spread.png", dpi=300)
print("wrote figure_regulon_spread.png")
