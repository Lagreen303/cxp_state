#!/usr/bin/env python3
"""Render Figure 3 (biological recapitulation, CxP regulon space).

Input : figure3_recapitulation.csv, figure3_tf_deltas.csv (compute_figure3.py)
Output: figure3_recapitulation.png

Standalone claim with a size-matched random-set null; NO cross-arm comparison,
because 0 of STAT1/STAT2/IRF9/IRF1/IRF7 survive into the gene arm's 2,000-HVG
panel and the comparison would be decided by feature selection, not prediction.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

GRP = [("Parse (held-out donor)", "IFN-beta", "Parse \u00b7 IFN-\u03b2"),
       ("Kang GSE96583", "IFN-beta", "Kang \u00b7 IFN-\u03b2"),
       ("Parse (held-out donor)", "IFN-gamma", "Parse \u00b7 IFN-\u03b3"),
       ("GSE178429", "IFN-gamma", "GSE178429 \u00b7 IFN-\u03b3")]
TFS = ["STAT1", "STAT2", "IRF9", "IRF1", "IRF7"]
OBS, PRED, GREY = "#8a8a8a", "#1b4f9c", "#8a8a8a"


def style():
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300,
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "font.family": "DejaVu Sans"})


def open_frame(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def paired(ax, R, col, xlim, xt, rng, logx=False, ref=None, ylabels=True):
    for gi, (ds, cy, lab) in enumerate(GRP):
        g = R[(R.dataset == ds) & (R.cytokine == cy)]
        for off, which, c in ((0.17, "observed", OBS), (-0.17, "predicted", PRED)):
            v = g[g.which == which][col].to_numpy()
            y = (len(GRP) - 1 - gi) + off
            ax.scatter(v, np.full(len(v), y) + rng.uniform(-0.055, 0.055, len(v)), s=10,
                       color=c, alpha=0.6, linewidths=0.3, edgecolors="white", zorder=3)
            ax.plot([np.median(v)] * 2, [y - 0.11, y + 0.11], color=c, lw=2.2,
                    solid_capstyle="butt", zorder=4)
    if ref is not None:
        ax.axvline(ref, color="#b03030", lw=0.9, ls=(0, (4, 2)), zorder=1)
    if logx:
        ax.set_xscale("log")
    ax.set_xlim(*xlim); ax.set_xticks(xt)
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_ylim(-0.6, len(GRP) - 0.4)
    ax.set_yticks(range(len(GRP)))
    ax.set_yticklabels([g[2] for g in GRP][::-1] if ylabels else [])
    ax.tick_params(axis="y", length=0)
    open_frame(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    D, O = Path(a.data_dir), Path(a.out_dir)
    O.mkdir(parents=True, exist_ok=True)
    style()
    R = pd.read_csv(D / "figure3_recapitulation.csv")
    T = pd.read_csv(D / "figure3_tf_deltas.csv")
    rng = np.random.default_rng(7)

    fig = plt.figure(figsize=(7.28, 6.15))
    gs = fig.add_gridspec(2, 2, left=0.145, right=0.985, top=0.905, bottom=0.075,
                          hspace=0.52, wspace=0.22)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axC, axD = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    paired(axA, R, "core_rank_median", (0.8, 900), [1, 10, 100, 666], rng, logx=True)
    axA.set_xlabel("Median rank of core TFs among 666 regulons")
    axA.set_title("Canonical TFs rank near the top of the prediction", loc="left", pad=5)

    sub = T[T.which == "predicted"]
    for k, tf_ in enumerate(TFS):
        v = sub[sub.tf == tf_].delta.dropna().to_numpy()
        y = len(TFS) - 1 - k
        axB.scatter(v, np.full(len(v), y) + rng.uniform(-0.17, 0.17, len(v)), s=8,
                    color=PRED, alpha=0.5, linewidths=0.3, edgecolors="white", zorder=3)
        axB.plot([np.median(v)] * 2, [y - 0.3, y + 0.3], color=PRED, lw=2.2,
                 solid_capstyle="butt", zorder=4)
    axB.axvline(0, color="#555555", lw=0.8, ls=(0, (4, 2)), zorder=1)
    axB.set_ylim(-0.6, len(TFS) - 0.4); axB.set_yticks(range(len(TFS)))
    axB.set_yticklabels(TFS[::-1]); axB.tick_params(axis="y", length=0)
    open_frame(axB)
    axB.set_xlabel("Predicted regulon activity \u0394")
    axB.set_title("Direction: every canonical TF predicted up", loc="left", pad=5)

    paired(axC, R, "null_pct", (0.60, 1.013), [0.7, 0.8, 0.9, 1.0], rng, ref=0.95)
    axC.set_xlabel("Percentile vs 10,000 size-matched random sets")
    axC.set_title("Core-set response exceeds a matched null", loc="left", pad=5)

    for gi, (ds, cy, lab) in enumerate(GRP):
        g = R[(R.dataset == ds) & (R.cytokine == cy)]
        y = len(GRP) - 1 - gi
        for off, which, c in ((0.17, "observed", OBS), (-0.17, "predicted", PRED)):
            s = g[g.which == which]
            val = (s[s.compartment == "myeloid"].core_mean.mean()
                   - s[s.compartment == "lymphoid"].core_mean.mean())
            axD.plot([0, val], [y + off] * 2, color=c, lw=1.0, zorder=2)
            axD.scatter([val], [y + off], s=26, color=c, zorder=3,
                        edgecolors="white", linewidths=0.5)
    axD.axvline(0, color="#555555", lw=0.8, ls=(0, (4, 2)), zorder=1)
    axD.set_ylim(-0.6, len(GRP) - 0.4); axD.set_yticks(range(len(GRP)))
    axD.set_yticklabels([]); axD.tick_params(axis="y", length=0)
    open_frame(axD)
    axD.set_xlim(-0.10, 1.66); axD.set_xticks([0, 0.5, 1.0, 1.5])
    axD.set_xlabel("Myeloid \u2212 lymphoid core response")
    axD.set_title("Compartment gradient is flattened", loc="left", pad=5)

    for ax, l in ((axA, "a"), (axB, "b"), (axC, "c"), (axD, "d")):
        ax.text(-0.08, 1.12, l, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", ha="right")
    fig.text(0.145, 0.955, "Observed", color=OBS, fontsize=7, ha="left")
    fig.text(0.215, 0.955, "Predicted", color=PRED, fontsize=7, ha="left")
    fig.text(0.985, 0.955, "one point per cell type", color=GREY, fontsize=7, ha="right")
    fig.savefig(O / "figure3_recapitulation.png")
    print("wrote", (O / "figure3_recapitulation.png").resolve())


if __name__ == "__main__":
    main()
