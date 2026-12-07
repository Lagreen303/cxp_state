#!/usr/bin/env python3
"""Reproduce the CxP external / internal validation figures.

Inputs (tidy per-cell-type tables produced by the gather scripts in this directory):
  external_all_per_celltype_v2.csv   gather_external_results.py
  internal_all90_allfeature.csv      gather_internal_signall.py
  cxp_celltype_winners.csv           gather_celltype_detail.py

Outputs: figure_external.png, figure_external_sign_all.png,
         figure_internal.png, figure_celltype_responders.png

Conventions fixed here and not to be changed silently:
  * methods on the Y axis, labelled in full; one point per cell type; median tick
  * cell types filtered to n_ctrl >= 50 (external); all 18 retained (internal)
  * sign agreement is the ALL-FEATURE column unless a panel says 'top 10%'
  * the 0.5 line on all-feature sign panels is a NOMINAL reference, not a
    calibrated null -- no matched permutation null has been computed for it
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

MIN_CTRL = 50

DS = [("kang", "Kang GSE96583", "IFN-\u03b2"), ("gse178429", "GSE178429", "IFN-\u03b3"),
      ("gse205095", "GSE205095", "TNF-\u03b1"), ("gse289019", "GSE289019", "TNF-\u03b1"),
      ("gse233917", "GSE233917", "IL-11")]

# (key in external table, key in internal table, label, colour)
METH = [("CxP 666 regulons - model",              "pathway_666|MODEL_CxP",      "CxP 666 regulons \u2014 model",              "#1b4f9c"),
        ("STATE top-666 genes - model",           "gene_top666|MODEL_Xstate",   "STATE top-666 genes \u2014 model",           "#a93226"),
        ("STATE 2,000 genes - model",             "gene_2000|MODEL_Xstate",     "STATE 2,000 genes \u2014 model",             "#e08b80"),
        ("STATE top-666 genes - cytokine mean",   "gene_top666|cytokine_mean",  "STATE top-666 genes \u2014 cytokine mean",   "#4f4f4f"),
        ("STATE 2,000 genes - cytokine mean",     "gene_2000|cytokine_mean",    "STATE 2,000 genes \u2014 cytokine mean",     "#a0a0a0"),
        ("STATE top-666 genes - additive",        "gene_top666|additive",       "STATE top-666 genes \u2014 additive",        "#4f4f4f"),
        ("STATE 2,000 genes - additive",          "gene_2000|additive",         "STATE 2,000 genes \u2014 additive",          "#a0a0a0"),
        ("STATE top-666 genes - cell-type mean",  "gene_top666|celltype_mean",  "STATE top-666 genes \u2014 cell-type mean",  "#4f4f4f"),
        ("STATE 2,000 genes - cell-type mean",    "gene_2000|celltype_mean",    "STATE 2,000 genes \u2014 cell-type mean",    "#a0a0a0")]

META_GREY = "#8a8a8a"


def style(sizes=(8, 7, 6)):
    base, ann, tick = sizes
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": None,
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "legend.fontsize": ann, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "font.family": "DejaVu Sans"})


def strip(ax, sub, keycol, mcol, ref, xlim, xt, show_y, rng):
    ax.axvline(ref, color="#555555", lw=0.8, ls=(0, (4, 2)), zorder=1)
    for k, (ext, intl, lab, col) in enumerate(METH):
        key = ext if keycol == "method" else intl
        v = sub[sub[keycol] == key][mcol].dropna().to_numpy()
        y = len(METH) - 1 - k
        if not len(v):
            continue
        ax.scatter(v, np.full(len(v), y) + rng.uniform(-0.16, 0.16, len(v)), s=8,
                   color=col, alpha=0.55, linewidths=0.3, edgecolors="white", zorder=3)
        ax.plot([np.median(v)] * 2, [y - 0.33, y + 0.33], color=col, lw=2.0,
                solid_capstyle="butt", zorder=4)
    ax.set_ylim(-0.6, len(METH) - 0.4)
    ax.set_xlim(*xlim)
    ax.set_xticks(xt)
    ax.set_yticks(range(len(METH)))
    ax.set_yticklabels([m[2] for m in METH][::-1] if show_y else [])
    ax.tick_params(axis="y", length=0)


def fig_external(d, out, sign_col, sign_lab, sign_xlim, sign_xt):
    mets = [(sign_col, sign_lab, 0.5, sign_xlim, sign_xt),
            ("pearson", "Pearson \u0394", 0.0, (-0.52, 0.92), [-0.4, 0.0, 0.4, 0.8]),
            ("spearman", "Spearman \u0394", 0.0, (-0.38, 0.66), [-0.2, 0.0, 0.2, 0.4, 0.6])]
    fig, axes = plt.subplots(len(DS), 3, figsize=(7.28, 10.0), sharex="col")
    rng = np.random.default_rng(42)
    for i, (key, name, cyt) in enumerate(DS):
        sub = d[d.dataset == key]
        nt = sub.cell_type.nunique()
        for j, (mcol, mlab, ref, xlim, xt) in enumerate(mets):
            strip(axes[i, j], sub, "method", mcol, ref, xlim, xt, j == 0, rng)
        axes[i, 0].text(0.0, 1.04, f"{name}  \u00b7  {cyt}  \u00b7  n = {nt} cell types",
                        transform=axes[i, 0].transAxes, ha="left", va="bottom",
                        fontsize=plt.rcParams["axes.titlesize"], color="#111111")
    for j, (mcol, mlab, ref, xlim, xt) in enumerate(mets):
        axes[0, j].text(0.0, 1.34, mlab, transform=axes[0, j].transAxes,
                        ha="left", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
    axes[0, -1].text(1.0, 1.34, "higher = better", transform=axes[0, -1].transAxes,
                     ha="right", va="bottom", fontsize=plt.rcParams["legend.fontsize"],
                     color=META_GREY)
    fig.subplots_adjust(left=0.305, right=0.985, top=0.935, bottom=0.038,
                        hspace=0.42, wspace=0.17)
    fig.savefig(out)
    plt.close(fig)


def fig_sign_all_row(d, out):
    fig, axes = plt.subplots(1, len(DS), figsize=(7.28, 3.35), sharey=True)
    rng = np.random.default_rng(42)
    for i, (key, name, cyt) in enumerate(DS):
        sub = d[d.dataset == key]
        nt = sub.cell_type.nunique()
        strip(axes[i], sub, "method", "sign_all", 0.5, (0.11, 0.80), [0.2, 0.4, 0.6], i == 0, rng)
        axes[i].set_title(f"{name}\n{cyt}  \u00b7  n = {nt}", loc="left", pad=5)
    fig.text(0.635, 0.035, "Sign agreement, all features", ha="center", va="bottom",
             fontsize=plt.rcParams["axes.labelsize"])
    fig.text(0.015, 0.955, "Sign agreement computed over every feature, not the top-moving 10%",
             ha="left", va="bottom", fontsize=plt.rcParams["axes.titlesize"])
    fig.text(0.99, 0.955, "higher = better", ha="right", va="bottom",
             fontsize=plt.rcParams["legend.fontsize"], color=META_GREY)
    fig.subplots_adjust(left=0.265, right=0.99, top=0.79, bottom=0.135, wspace=0.14)
    fig.savefig(out)
    plt.close(fig)


def fig_internal(M, out):
    mets = [("sign_all", "Sign agreement, all features", 0.5, (0.26, 0.80), [0.3, 0.4, 0.5, 0.6, 0.7]),
            ("pearson_delta", "Pearson \u0394", 0.0, (-0.30, 0.72), [-0.2, 0.0, 0.2, 0.4, 0.6]),
            ("spearman_delta", "Spearman \u0394", 0.0, (-0.22, 0.66), [-0.2, 0.0, 0.2, 0.4, 0.6])]
    fig, axes = plt.subplots(1, 3, figsize=(7.28, 3.15), sharey=True)
    rng = np.random.default_rng(42)
    for j, (mcol, mlab, ref, xlim, xt) in enumerate(mets):
        strip(axes[j], M, "key", mcol, ref, xlim, xt, j == 0, rng)
        axes[j].set_title(mlab, loc="left", pad=5)
    nt = M.cell_type.nunique()
    fig.text(0.013, 0.945, f"Parse held-out donor  \u00b7  all 90 cytokines  \u00b7  n = {nt} cell types",
             ha="left", va="bottom", fontsize=plt.rcParams["axes.titlesize"], color="#111111")
    fig.text(0.99, 0.945, "higher = better", ha="right", va="bottom",
             fontsize=plt.rcParams["legend.fontsize"], color=META_GREY)
    fig.subplots_adjust(left=0.305, right=0.985, top=0.80, bottom=0.075, wspace=0.17)
    fig.savefig(out)
    plt.close(fig)


def fig_responders(R, out):
    from scipy.stats import spearmanr
    MYE = {"CD14 Mono", "CD16 Mono", "cDC", "pDC"}
    OFF = {"cDC": (4, 4), "CD14Mo": (4, -7), "CD16Mo": (-30, -8), "pDC": (4, 3)}
    fig, axes = plt.subplots(1, 5, figsize=(7.28, 3.05), sharey=True)
    for i, (ds, name, cyt) in enumerate(DS):
        ax = axes[i]
        s = R[R.dataset == ds]
        rho, p = spearmanr(s.cxp_sign10, s.obs_l2_pathway)
        ax.axhline(0.5, color="#777777", lw=0.7, ls=(0, (4, 2)), zorder=1)
        win = s.margin > 0
        ax.scatter(s.obs_l2_pathway[~win], s.cxp_sign10[~win], s=26, facecolors="white",
                   edgecolors="#888888", linewidths=0.9, zorder=3)
        ax.scatter(s.obs_l2_pathway[win], s.cxp_sign10[win], s=30, color="#1b4f9c",
                   edgecolors="white", linewidths=0.5, zorder=4)
        top = s.loc[s.cxp_sign10.idxmax(), "cell_type"]
        for _, r in s.iterrows():
            nm = r.cell_type.replace(" Mono", "Mo")
            if nm in OFF:
                ax.annotate(nm, (r.obs_l2_pathway, r.cxp_sign10), textcoords="offset points",
                            xytext=OFF[nm], fontsize=4.9, color="#333333", zorder=6)
            elif r.cell_type == top:
                ax.annotate(nm.replace("B Intermediate_Memory", "B Int/Mem"),
                            (r.obs_l2_pathway, r.cxp_sign10), textcoords="offset points",
                            xytext=(4, 4), fontsize=4.9, color="#1b4f9c", zorder=6)
        ttl = f"{name} \u00b7 {cyt}\n\u03c1 = {rho:+.2f}, p = {p:.3f}" if p < 0.05 else \
              f"{name} \u00b7 {cyt}\n\u03c1 = {rho:+.2f}, p = {p:.2f}"
        ax.set_title(ttl, loc="left", pad=4)
        ax.margins(x=0.20, y=0.14)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("CxP sign agreement (top 10%)", labelpad=6)
    fig.text(0.60, 0.030, "Observed response magnitude, \u2016\u0394\u2016 in pathway space",
             ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"])
    fig.text(0.013, 0.955,
             "Filled = CxP beats every gene-space method on this cell type; open = it does not",
             ha="left", va="bottom", fontsize=plt.rcParams["legend.fontsize"], color=META_GREY)
    fig.subplots_adjust(left=0.098, right=0.995, top=0.735, bottom=0.175, wspace=0.17)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    D, O = Path(a.data_dir), Path(a.out_dir)
    O.mkdir(parents=True, exist_ok=True)
    style()

    ext = pd.read_csv(D / "external_all_per_celltype_v2.csv")
    ext = ext[ext.n_ctrl >= MIN_CTRL]
    fig_external(ext, O / "figure_external.png", "sign_all",
                 "Sign agreement, all features", (0.11, 0.82), [0.2, 0.4, 0.6, 0.8])
    fig_external(ext, O / "figure_external_top10.png", "sign10",
                 "Sign agreement (top 10%)", (0.24, 1.00), [0.4, 0.6, 0.8, 1.0])
    fig_sign_all_row(ext, O / "figure_external_sign_all.png")

    intl = pd.read_csv(D / "internal_all90_allfeature.csv")
    fig_internal(intl, O / "figure_internal.png")

    resp = pd.read_csv(D / "cxp_celltype_winners.csv")
    fig_responders(resp, O / "figure_celltype_responders.png")
    print("wrote figures to", O.resolve())


if __name__ == "__main__":
    main()
