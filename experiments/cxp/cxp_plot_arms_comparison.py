#!/usr/bin/env python3
"""Cross-arm comparison: CxP latent (666 regulons) vs X_state gene (2,000 HVGs).

The two arms predict into different spaces, so pearson_delta is NOT comparable
between them - dimensionality and correlation structure both differ. The figure
therefore leads on the quantities that are space-free (sign agreement stratified
by observed effect size, and cytokine retrieval rank out of 90) and shows
pearson_delta only with an explicit non-comparability label.

Reads only committed outputs:
  <cxp_run>/eval_best.ckpt/pathway_delta_metrics/{per_celltype.csv, sign_concordance/}
  <xstate_run>/gene_eval_best.ckpt/{per_celltype.csv, sign_concordance/}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY, RED = "#1f6fb4", "#c1611f", "#8c8c8c", "#b03030"
STRATA = ["1pct", "5pct", "10pct", "25pct", "50pct", "100pct"]
XLAB = ["top 1%", "top 5%", "top 10%", "top 25%", "top 50%", "all"]


def style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "font.size": 8,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "savefig.bbox": "tight"})


def panel_letter(ax, letter):
    ax.text(-0.08, 1.12, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="right")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxp-dir", required=True,
                    help="<cxp_run>/eval_best.ckpt/pathway_delta_metrics")
    ap.add_argument("--gene-dir", required=True, help="<xstate_run>/gene_eval_best.ckpt")
    ap.add_argument("--cxp-retrieval", required=True)
    ap.add_argument("--gene-retrieval", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    C, G = Path(args.cxp_dir), Path(args.gene_dir)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    style()

    cs = json.loads((C / "sign_concordance" / "sign_concordance_summary.json").read_text())
    gs = json.loads((G / "sign_concordance" / "sign_concordance_summary.json").read_text())
    cr = json.loads(Path(args.cxp_retrieval).read_text())
    gr = json.loads(Path(args.gene_retrieval).read_text())
    cct = pd.read_csv(C / "pathway_delta_metrics_per_celltype.csv")
    gct = pd.read_csv(G / "pathway_delta_metrics_per_celltype.csv")
    for d in (cct, gct):
        d["l2_ratio"] = d.pred_delta_l2_mean / d.real_delta_l2_mean

    fig = plt.figure(figsize=(7.6, 5.8))
    gsp = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.34)

    ax = fig.add_subplot(gsp[0, 0])
    x = np.arange(len(STRATA))
    ax.plot(x, [cs["observed"][f"sign_agree_top{s}_mean"] for s in STRATA], "o-",
            color=ORANGE, ms=5, lw=1.5, label="CxP latent (666 regulons)")
    ax.plot(x, [gs["observed"][f"sign_agree_top{s}_mean"] for s in STRATA], "s-",
            color=BLUE, ms=5, lw=1.5, label="X_state gene (2,000 genes)")
    ax.axhline(cs["null"]["sign_top10_mean"], color=ORANGE, lw=0.9, ls=":")
    ax.axhline(gs["null"]["sign_top10_mean"], color=BLUE, lw=0.9, ls=":")
    ax.text(4.1, cs["null"]["sign_top10_mean"] + 0.012, "label-permutation null",
            color=GREY, fontsize=6, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(XLAB, fontsize=6)
    ax.set_ylabel("sign agreement"); ax.set_ylim(0.4, 0.82)
    ax.set_xlabel("genes / regulons ranked by |observed \u0394|")
    ax.set_title("Direction: the latent arm is well above its null,\nthe gene arm barely is")
    ax.legend(frameon=False, fontsize=6, loc="upper right")

    ax = fig.add_subplot(gsp[0, 1])
    met = ["top1_mean_realquery", "top5_mean_realquery", "top10_mean_realquery"]
    x = np.arange(3); w = 0.37
    ax.bar(x - w / 2, [cr[m] for m in met], w, color=ORANGE, label="CxP latent")
    ax.bar(x + w / 2, [gr[m] for m in met], w, color=BLUE, label="X_state gene")
    for xi, m in zip(x - w / 2, met):
        ax.text(xi, cr[m] + 0.012, f"{cr[m]:.2f}", ha="center", fontsize=6)
    for xi, m in zip(x + w / 2, met):
        ax.text(xi, gr[m] + 0.012, f"{gr[m]:.2f}", ha="center", fontsize=6)
    ax.axhline(cr["chance_top1"], color=RED, lw=0.9, ls="--")
    ax.text(2.45, cr["chance_top1"] + 0.015, "chance (top-1)", color=RED, fontsize=6, ha="right")
    ax.set_xticks(x); ax.set_xticklabels(["top-1", "top-5", "top-10"], fontsize=7)
    ax.set_ylabel("fraction of 90 cytokines retrieved"); ax.set_ylim(0, 0.62)
    ax.set_title("Cytokine identity, observed-query")
    ax.legend(frameon=False, fontsize=6, loc="upper left")

    ax = fig.add_subplot(gsp[1, 0])
    for i, (d, col) in enumerate(((cct, ORANGE), (gct, BLUE))):
        xs = np.random.default_rng(0).normal(i, 0.055, len(d))
        ax.scatter(xs, d.l2_ratio, s=20, color=col, alpha=0.75, lw=0)
        ax.hlines(d.l2_ratio.median(), i - 0.22, i + 0.22, color="black", lw=1.6)
        ax.text(i, d.l2_ratio.median() + 0.09, f"{d.l2_ratio.median():.2f}",
                ha="center", fontsize=6.5)
    ax.axhline(1.0, color=RED, lw=1.0, ls="--")
    ax.text(1.48, 1.04, "perfect amplitude", color=RED, fontsize=6, ha="right")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["CxP latent", "X_state gene"], fontsize=7)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylabel("predicted / observed \u2016\u0394\u2016\u2082")
    ax.set_title("Opposite amplitude errors:\ncompression vs overshoot")

    ax = fig.add_subplot(gsp[1, 1])
    for i, (d, col) in enumerate(((cct, ORANGE), (gct, BLUE))):
        xs = np.random.default_rng(1).normal(i, 0.055, len(d))
        ax.scatter(xs, d.pearson_delta_mean, s=20, color=col, alpha=0.75, lw=0)
        ax.hlines(d.pearson_delta_mean.median(), i - 0.22, i + 0.22, color="black", lw=1.6)
        ax.text(i, d.pearson_delta_mean.median() + 0.028,
                f"{d.pearson_delta_mean.median():.2f}", ha="center", fontsize=6.5)
    ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["666 regulons", "2,000 genes"], fontsize=7)
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylabel("pearson_delta, per cell type")
    ax.set_title("Different target spaces \u2014 not a head-to-head")
    ax.text(0.5, -0.30, "dimensionality and correlation\nstructure differ; shown for record",
            transform=ax.transAxes, ha="center", fontsize=5.8, color=GREY)

    for L, a in zip("abcd", fig.axes):
        panel_letter(a, L)
    p = out / "cxp_vs_xstate_arms.png"
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)

    tab = pd.DataFrame([
        {"arm": "CxP latent (666 regulons)", "pearson_delta_celltype_median": cct.pearson_delta_mean.median(),
         "sign_top10": cs["observed"]["sign_agree_top10pct_mean"], "sign_top10_null": cs["null"]["sign_top10_mean"],
         "retrieval_top1_realquery": cr["top1_mean_realquery"], "l2_ratio_median": cct.l2_ratio.median()},
        {"arm": "X_state gene (2,000 HVGs)", "pearson_delta_celltype_median": gct.pearson_delta_mean.median(),
         "sign_top10": gs["observed"]["sign_agree_top10pct_mean"], "sign_top10_null": gs["null"]["sign_top10_mean"],
         "retrieval_top1_realquery": gr["top1_mean_realquery"], "l2_ratio_median": gct.l2_ratio.median()},
    ])
    tab.to_csv(out / "cxp_vs_xstate_arms.csv", index=False)
    print(f"[fig] {p}")
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
