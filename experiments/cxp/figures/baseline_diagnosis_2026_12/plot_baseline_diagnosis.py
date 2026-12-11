#!/usr/bin/env python
"""Regenerate every baseline-diagnosis figure on Iridis from the tables in this directory.

Figures: figure_response_decomposition.png, figure_component_ladder.png,
         figure_heatmap_summary.png, figure_dar_volcanoes.png,
         figure_attribution_revisited.png
(The 6-panel response heatmap itself is produced by plot_response_heatmaps.py.)
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt
BD = Path(__file__).resolve().parent
mpl.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white"})
GREY = "#6e6e6e"
def pl(ax, s, x=-0.14, y=1.12):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")

DEC = pd.read_csv(BD / "response_decomposition.csv")
LAD = pd.read_csv(BD / "component_ladder.csv")
NZ  = pd.read_csv(BD / "decomposition_noise.csv")
HS  = pd.read_csv(BD / "heatmap_summary.csv")
RS  = pd.read_csv(BD / "attribution_rank_shift.csv")
FA  = pd.read_csv(BD / "attribution_family_common_mode.csv")
PL_ = pd.read_csv(BD / "pc1_loadings.csv")

# ---- 1 decomposition -------------------------------------------------------
COMP = ["ss_global_", "ss_celltype", "ss_cytokine", "ss_interaction"]
CLAB = ["global", "cell type", "cytokine", "cell type x cytokine"]
CCOL = ["#c6c6c6", "#8f8f8f", "#117a65", "#1b4f9c"]
order = ["observed", "matched lookup", "CxP model", "additive", "cytokine mean", "cell-type mean"]
D = DEC.set_index("source").loc[order]
fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.3), gridspec_kw={"width_ratios": [1.35, 1.15, 0.9]})
ax = axs[0]; y = np.arange(len(order)); left = np.zeros(len(order))
for cc, lab, col in zip(COMP, CLAB, CCOL):
    v = D[cc].to_numpy(); ax.barh(y, v, left=left, color=col, label=lab, height=0.68, zorder=2); left += v
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_xlim(0, 1); ax.set_xlabel("share of response energy (sum of squares)")
ax.set_title("Variance decomposition of the 666-regulon response", fontsize=9, pad=6)
ax.legend(frameon=False, fontsize=7.4, loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=4,
          handletextpad=0.5, columnspacing=1.3)
ax = axs[1]; x = np.arange(len(NZ)); w = 0.27
ax.bar(x - w, NZ.raw_share_halfA, width=w, color="#c6c6c6", label="raw share", zorder=2)
ax.bar(x, NZ.split_half_r, width=w, color="#8f8f8f", label="split-half r", zorder=2)
ax.bar(x + w, NZ.reproducible_share_renorm, width=w, color="#1b4f9c", label="reproducible share", zorder=2)
ax.set_xticks(x); ax.set_xticklabels(["global", "cell type", "cytokine", "interaction"], fontsize=7.8)
ax.set_ylim(0, 1.12); ax.set_title("Noise correction: what survives a split half", fontsize=9, pad=6)
ax.legend(frameon=False, fontsize=7.4, loc="upper left")
ax.text(0.985, 0.995, f"{NZ.reproducible_share.sum():.1%} of measured response\nenergy reproduces across halves",
        transform=ax.transAxes, fontsize=7.2, color=GREY, ha="right", va="top")
ax = axs[2]; src = ["observed", "CxP model"]; xx = np.arange(2); w2 = 0.33
ax.bar(xx - w2 / 2, [DEC.set_index('source').loc[s, 'pc1_frac'] for s in src], width=w2,
       color=["#117a65", "#1b4f9c"], zorder=2)
ax.bar(xx + w2 / 2, [DEC.set_index('source').loc[s, 'median_pairwise_cos'] for s in src], width=w2,
       color=["#7fc4b4", "#7da3d4"], zorder=2)
ax.set_xticks(xx); ax.set_xticklabels(src, fontsize=8); ax.set_ylim(0, 0.35)
ax.set_title("Shared structure among responses", fontsize=9, pad=6)
for i, s in enumerate(src):
    ax.text(i - w2 / 2, DEC.set_index('source').loc[s, 'pc1_frac'] + 0.008, "PC1", ha="center", fontsize=7, color=GREY)
    ax.text(i + w2 / 2, DEC.set_index('source').loc[s, 'median_pairwise_cos'] + 0.008, "median\ncos", ha="center", fontsize=7, color=GREY)
for a, l in zip(axs, "abc"): pl(a, l)
fig.subplots_adjust(left=0.115, right=0.99, top=0.88, bottom=0.26, wspace=0.33)
fig.savefig(BD / "figure_response_decomposition.png", dpi=300); plt.close(fig)

# ---- 2 ladder --------------------------------------------------------------
L = LAD.set_index("predictor")
rows = ["0. global mean", "1b. cell-type main effect only", "1. + cytokine main effect",
        "2. + cell type (additive)", "3. + interaction (matched lookup)", "CxP model"]
lab = ["global mean", "cell-type main effect only", "+ cytokine main effect",
       "+ cell type (additive)", "+ interaction (matched lookup)", "CxP model"]
col = ["#c6c6c6", "#ababab", "#8f8f8f", "#6e6e6e", "#117a65", "#1b4f9c"]
fig2, ax2 = plt.subplots(1, 3, figsize=(13.4, 4.0))
for k, (met, ttl, lo, hi) in enumerate([("WMSE", "WMSE (lower is better)", 0, 0.105),
                                        ("Pearson", "Pearson delta", 0, 0.56),
                                        ("SignAll", "sign agreement, all 666", 0.5, 0.70)]):
    a = ax2[k]; y = np.arange(len(rows)); v = [L.loc[r, met] for r in rows]
    a.barh(y, v, color=col, height=0.68, zorder=2)
    a.set_yticks(y); a.set_yticklabels(lab if k == 0 else [], fontsize=7.8)
    a.set_ylim(len(rows) - 0.5, -0.5); a.set_xlim(lo, hi); a.set_title(ttl, fontsize=9, pad=6)
    a.axvline(L.loc["1. + cytokine main effect", met], color="#a93226", lw=1.0, ls="--", zorder=3)
    for i, val in enumerate(v):
        a.text(val + (hi - lo) * 0.012, i, f"{val:.3f}", va="center", fontsize=6.8, color=GREY)
    pl(a, "abc"[k])
fig2.text(0.012, 0.985, "Nested components of the training-donor response, scored against held-out donors", fontsize=11, va="top")
fig2.text(0.012, 0.945, "Dashed line = the cytokine main effect alone, a single 666-vector per cytokine reused for every cell type. "
          "CxP does not reach it on any of the three metrics.", fontsize=8, color=GREY, va="top")
fig2.subplots_adjust(left=0.195, right=0.985, top=0.80, bottom=0.09, wspace=0.10)
fig2.savefig(BD / "figure_component_ladder.png", dpi=300); plt.close(fig2)

# ---- 3 heatmap summary -----------------------------------------------------
obs = HS[HS.source == "observed"].set_index("cell_type")["rms"]
HS["rms_vs_obs"] = HS.apply(lambda r: r["rms"] / obs[r["cell_type"]], axis=1)
order3 = ["observed", "matched training lookup", "CxP model", "additive", "cytokine mean", "cell-type mean"]
COL = {"observed": "#117a65", "matched training lookup": "#6e6e6e", "CxP model": "#1b4f9c",
       "additive": "#8f8f8f", "cytokine mean": "#ababab", "cell-type mean": "#c6c6c6"}
fig3, ax3 = plt.subplots(1, 3, figsize=(13.4, 4.2))
rng = np.random.default_rng(3)
for k, (met, ttl, lim, ref) in enumerate([
        ("pearson_vs_observed", "Pearson with the observed matrix, pooled within cell type", (0, 1.02), None),
        ("rms_vs_obs", "magnitude, relative to observed (same cell type)", (0, 1.15), 1.0),
        ("sign_agree", "sign agreement with observed, all 666", (0.45, 1.02), None)]):
    a = ax3[k]
    for i, s in enumerate(order3):
        v = HS.loc[HS.source == s, met].to_numpy()
        a.scatter(v, i + rng.uniform(-0.17, 0.17, v.size), s=11, color=COL[s], alpha=0.75, linewidths=0, zorder=2)
        a.plot([np.median(v)] * 2, [i - 0.32, i + 0.32], color="#111111", lw=1.6, zorder=3)
    if ref is not None: a.axvline(ref, color="#a93226", lw=1.0, ls="--", zorder=1)
    a.set_yticks(range(len(order3))); a.set_yticklabels(order3 if k == 0 else [], fontsize=7.8)
    a.set_ylim(len(order3) - 0.5, -0.5); a.set_xlim(*lim); a.set_title(ttl, fontsize=8.6, pad=6)
    a.text(0.012, 0.985, "abc"[k], transform=a.transAxes, fontsize=10, fontweight="bold", va="top")
fig3.text(0.012, 0.985, "What the response heatmaps show, quantified: one point per cell type, bar = median", fontsize=11, va="top")
fig3.text(0.012, 0.947, "Held-out donors, 666 regulons. Dashed line in b marks parity with the observed response magnitude in the same cell type.",
          fontsize=8, color=GREY, va="top")
fig3.subplots_adjust(left=0.165, right=0.99, top=0.80, bottom=0.09, wspace=0.10)
fig3.savefig(BD / "figure_heatmap_summary.png", dpi=300); plt.close(fig3)

# ---- 4 volcanoes -----------------------------------------------------------
VX = np.load(BD / "volcano_extract.npz", allow_pickle=True)
CYTO = str(VX["cytokine"][0]); CTS = [str(x) for x in VX["cell_types"]]
fig4, axs4 = plt.subplots(2, 4, figsize=(14.6, 7.4), sharey="row")
for row, space in enumerate(("regulon", "gene")):
    for colx, t in enumerate(CTS):
        a = axs4[row, colx]
        dl = VX[f"{space}|{t}|delta"].astype(float)
        q = np.clip(VX[f"{space}|{t}|nlq_percell"].astype(float), 0, 60)
        sig = q > -np.log10(0.05)
        if space == "regulon":
            ok = VX[f"{space}|{t}|model_sign_ok"].astype(bool)
            a.scatter(dl[~sig], q[~sig], s=5, color="#d8d8d8", linewidths=0, zorder=1)
            a.scatter(dl[sig & ok], q[sig & ok], s=9, color="#1b4f9c", linewidths=0, zorder=3,
                      label="model sign correct" if (row == 0 and colx == 0) else None)
            a.scatter(dl[sig & ~ok], q[sig & ~ok], s=9, color="#a93226", linewidths=0, zorder=3,
                      label="model sign wrong" if (row == 0 and colx == 0) else None)
        else:
            a.scatter(dl[~sig], q[~sig], s=4, color="#d8d8d8", linewidths=0, zorder=1)
            a.scatter(dl[sig], q[sig], s=7, color="#6e6e6e", linewidths=0, zorder=3)
        a.axhline(-np.log10(0.05), color="#a93226", lw=0.8, ls="--", zorder=2)
        a.axvline(0, color="#999999", lw=0.6, zorder=1)
        if row == 0: a.set_title(t, fontsize=8.6, pad=5)
        a.text(0.03, 0.95, f"{int(sig.sum())} / {sig.size} significant", transform=a.transAxes,
               fontsize=6.8, color=GREY, va="top")
        if colx == 0:
            a.set_ylabel(("regulons" if space == "regulon" else "genes") + "\n$-\\log_{10}$ FDR", fontsize=8)
        if row == 1:
            a.set_xlabel("mean activity change versus PBS" if space == "regulon" else "mean log-expression change", fontsize=7.6)
h, l = axs4[0, 0].get_legend_handles_labels()
fig4.legend(h, l, frameon=False, fontsize=8.2, loc="lower center", ncol=2, bbox_to_anchor=(0.54, -0.005))
fig4.text(0.008, 0.99, f"Cell-type-specific differential activation and expression, {CYTO} versus PBS", fontsize=11.5, va="top")
fig4.text(0.008, 0.958, "Per-cell Mann-Whitney, Benjamini-Hochberg across features, all donors, <=50 cells per donor x cell type x condition. "
          "Top row 666 regulons, bottom row the 2,000-gene panel.", fontsize=8, color=GREY, va="top")
fig4.subplots_adjust(left=0.065, right=0.99, top=0.88, bottom=0.115, wspace=0.12, hspace=0.26)
fig4.savefig(BD / "figure_dar_volcanoes.png", dpi=300); plt.close(fig4)

# ---- 5 attribution ---------------------------------------------------------
fig5, axs5 = plt.subplots(1, 3, figsize=(14.2, 4.6), gridspec_kw={"width_ratios": [1.0, 1.25, 1.05]})
po = PL_[PL_.library == "observed"].head(16)
a = axs5[0]; yy = np.arange(len(po))
a.barh(yy, po.loading.to_numpy(), color="#117a65", height=0.68, zorder=2)
a.set_yticks(yy); a.set_yticklabels(po.regulon.tolist(), fontsize=7)
a.set_ylim(len(po) - 0.5, -0.5); a.set_xlim(0, 0.215)
a.set_xlabel("loading on the leading shared component", fontsize=7.8)
a.set_title("The shared component is a JAK-STAT / NF-kB\nactivation axis (observed library)", fontsize=8.8, pad=6)
a.text(0.985, 0.5, f"PC1 carries\n{PL_[PL_.library=='observed'].pc1_share.iloc[0]:.1%} of observed\nand "
       f"{PL_[PL_.library=='model'].pc1_share.iloc[0]:.1%} of predicted\nresponse energy",
       transform=a.transAxes, fontsize=6.9, color=GREY, ha="right", va="center")
sub = FA[(FA.disease == "SLE") & (FA.library == "observed")].pivot(index="family", columns="mode", values="cosine").sort_values("raw")
a = axs5[1]; yy = np.arange(len(sub))
a.hlines(yy, sub["raw"], sub["common mode removed"], color="#cccccc", lw=1.2, zorder=1)
a.scatter(sub["raw"], yy, s=26, color="#e67e22", zorder=3, label="raw")
a.scatter(sub["common mode removed"], yy, s=26, color="#1b4f9c", zorder=3, label="common mode removed")
a.axvline(0, color="#999999", lw=0.7, zorder=1)
a.set_yticks(yy); a.set_yticklabels([s.replace("_", " ") for s in sub.index], fontsize=7)
a.set_ylim(-0.6, len(sub) - 0.4); a.set_xlabel("cosine with the lupus axis", fontsize=7.8)
a.set_title("Family attribution for SLE, observed library", fontsize=8.8, pad=6)
a.legend(frameon=False, fontsize=7.2, loc="lower right")
RSo = RS.sort_values("spearman_raw_vs_residual")
a = axs5[2]; yy = np.arange(len(RSo))
a.barh(yy, RSo.spearman_raw_vs_residual,
       color=["#1b4f9c" if x == "model" else "#117a65" for x in RSo.library], height=0.7, zorder=2)
a.set_yticks(yy); a.set_yticklabels([f"{d} ({l})" for d, l in zip(RSo.disease, RSo.library)], fontsize=6.6)
a.set_ylim(len(RSo) - 0.5, -0.5); a.set_xlim(0, 1)
a.set_xlabel("Spearman, raw versus common-mode-removed ranking", fontsize=7.6)
a.set_title("How much attribution is cytokine-specific", fontsize=8.8, pad=6)
for i, v in enumerate(RSo.spearman_raw_vs_residual):
    a.text(v + 0.012, i, f"{v:.2f}", va="center", fontsize=6.3, color=GREY)
for ax_, l in zip(axs5, "abc"):
    ax_.text(0.015, 0.99, l, transform=ax_.transAxes, fontsize=10, fontweight="bold", va="top")
fig5.text(0.008, 0.985, "Attribution re-examined: how much of it survives removing the shared response component", fontsize=11.3, va="top")
fig5.subplots_adjust(left=0.085, right=0.99, top=0.845, bottom=0.115, wspace=0.52)
fig5.savefig(BD / "figure_attribution_revisited.png", dpi=300); plt.close(fig5)
print("regenerated 5 figures")
