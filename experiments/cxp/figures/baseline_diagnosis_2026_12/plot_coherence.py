#!/usr/bin/env python
"""figure_coherence.png from regulon_coherence_transfer.csv and coherence_strata.csv
(both written by cellxpathway/scripts/coherence_transfer.py).

Panel a: per-regulon within-regulon co-expression coherence on Parse against mean
Parse-to-external sign agreement over 52 dataset x cell type.
Panel b: transfer when the 666-dimensional feature set is restricted by coherence, against
the co-expression-control reference lines from null_transfer_two_controls.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BD = Path(__file__).resolve().parent
CR = pd.read_csv(BD / "regulon_coherence_transfer.csv")
CS = pd.read_csv(BD / "coherence_strata.csv")
S = pd.read_csv(BD / "null_transfer_two_controls.csv")
ref = {m: float(S[(S.null == "coexpr") & (S.metric == m)].null_mean.iloc[0])
       for m in ["sign_agree", "pearson"]}

fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.0, 1.08]})
a = axs[0]; ok = CR.coherence.notna()
a.scatter(CR.coherence[ok], CR.sign_agree[ok], s=7, alpha=0.45, color="#1b4f9c",
          linewidths=0, zorder=2)
a.set_xscale("symlog", linthresh=0.005)
a.axhline(0.5, color="#555", lw=0.8, ls=":", zorder=1)
a.set_xlabel("within-regulon co-expression coherence\n(mean pairwise r among member genes, Parse)",
             fontsize=8)
a.set_ylabel("mean Parse to external sign agreement\n(52 dataset x cell type)", fontsize=8)
a.set_title("Coherence does not predict which regulons transfer", fontsize=9, pad=6)
rr = stats.spearmanr(CR.coherence[ok], CR.sign_agree[ok])
a.text(0.035, 0.965, f"Spearman = {rr.statistic:.3f}, p = {rr.pvalue:.2f}, n = {int(ok.sum())}\n"
       f"median coherence {CR.coherence.median():.4f} "
       f"(IQR {CR.coherence.quantile(.25):.4f}-{CR.coherence.quantile(.75):.4f})",
       transform=a.transAxes, fontsize=7, va="top", color="#444")

a = axs[1]
order = ["bottom 25% coherent", "bottom 50% coherent", "all", "top 75% coherent",
         "top 50% coherent", "top 33% coherent", "top 25% coherent", "top 10% coherent"]
CS = CS.set_index("subset").loc[order].reset_index()
y = np.arange(len(CS)); h = 0.38
a.barh(y + h / 2, CS.sign_agree, h, color="#1b4f9c", label="sign agreement", zorder=2)
a.barh(y - h / 2, CS.pearson, h, color="#7fa8d6", label="Pearson", zorder=2)
a.axvline(ref["sign_agree"], color="#d35400", lw=1.3, ls="--", zorder=3)
a.axvline(ref["pearson"], color="#d35400", lw=1.3, ls=":", zorder=3)
a.annotate("co-expression modules, sign", (ref["sign_agree"], -0.62), fontsize=6.4,
           color="#d35400", rotation=90, ha="right", va="bottom")
a.annotate("co-expression modules, Pearson", (ref["pearson"], -0.62), fontsize=6.4,
           color="#d35400", rotation=90, ha="right", va="bottom")
a.set_yticks(y)
a.set_yticklabels([f"{s}  (n={int(n)})" for s, n in zip(CS.subset, CS.n_feat)], fontsize=7)
a.set_xlabel("Parse to external agreement", fontsize=8); a.set_xlim(0, 0.76)
a.set_title("Filtering CollecTRI by coherence does not close the gap", fontsize=9, pad=6)
a.legend(frameon=False, fontsize=7.2, loc="upper left", bbox_to_anchor=(0.80, 1.0))
for ax_, l in zip(axs, "ab"):
    ax_.text(0.015, 0.995, l, transform=ax_.transAxes, fontsize=10, fontweight="bold", va="top")
fig.text(0.006, 0.985, "Within-regulon co-expression coherence is not the mechanism behind "
                       "the co-expression control's advantage", fontsize=10.6, va="top")
fig.subplots_adjust(left=0.085, right=0.995, top=0.80, bottom=0.155, wspace=0.44)
fig.savefig(BD / "figure_coherence.png", dpi=300)
print("wrote figure_coherence.png")
