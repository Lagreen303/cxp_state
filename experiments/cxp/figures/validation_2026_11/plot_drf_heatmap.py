#!/usr/bin/env python
"""Dynamic range fraction (DRF) of each calibrated metric, regulon vs gene space.

Panel a: DRF per metric x (space, negative control). Anchored controls are primary;
the two right-hand columns keep the RAW (unanchored) N1 control so its inflation is
visible rather than hidden.
Panel b: DRF against the number of significant features per condition (raw control).
"""
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from pathlib import Path

# figure-style helpers are injected into the analysis kernel; provide equivalents when absent
try:
    apply_figure_style
except NameError:
    META_GREY = "#6b6b6b"
    def apply_figure_style(sizes=(8, 7, 6)):
        import matplotlib as mpl
        b, m, s = sizes
        mpl.rcParams.update({"font.size": b, "axes.titlesize": b, "axes.labelsize": b,
                             "legend.fontsize": m, "xtick.labelsize": s, "ytick.labelsize": s,
                             "figure.dpi": 300, "savefig.dpi": 300, "axes.titlelocation": "left"})
    def set_frame(ax, style="open"):
        if style == "none":
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
        elif style == "open":
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    def panel_letter(ax, letter, case="lower"):
        ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=11, ha="right", va="bottom")


A = pd.read_csv("drf_summary_anchored.csv")
R = pd.read_csv("drf_summary.csv")          # raw (unanchored) negative controls
B = pd.read_csv("drf_by_sigbin.csv")

METRICS = [("DRF_NIR","Retrieval, normalised rank"), ("DRF_PDS","Retrieval, perturbation discrimination"),
           ("DRF_WMSE","Weighted MSE"), ("DRF_WeightedR2_dCtrl",u"Weighted R\u00b2 on \u0394"),
           ("DRF_Pearson_dCtrl",u"Pearson on \u0394"), ("DRF_WMAE","Weighted MAE"),
           ("DRF_MSE","MSE"), ("DRF_R2_dCtrl",u"R\u00b2 on \u0394"),
           ("DRF_SignAgree_top10","Sign agreement, top 10%"), ("DRF_MAE","MAE"),
           ("DRF_SignAgree_all","Sign agreement, all features")]

RET = pd.read_csv("drf_retrieval_anchored.csv") if Path("drf_retrieval_anchored.csv").exists() else None

def col(df, space, nc):
    r = df[(df.space == space) & (df.negative_control == nc)]
    return r.iloc[0] if len(r) else None

COLS = [("regulon", "N1_dataset_mean_anchored", A, "TF activity\n(666)", "dataset mean"),
        ("gene",    "N1_dataset_mean_anchored", A, "gene\n(2,000)",      "dataset mean"),
        ("regulon", "N2_cytokine_mean_anchored", A, "TF activity\n(666)", "cytokine mean"),
        ("gene",    "N2_cytokine_mean_anchored", A, "gene\n(2,000)",      "cytokine mean"),
        ("regulon", "N1_dataset_mean", R, "TF activity\n(666)", "dataset mean"),
        ("gene",    "N1_dataset_mean", R, "gene\n(2,000)",      "dataset mean")]

M = np.full((len(METRICS), len(COLS)), np.nan)
TXT = [["" for _ in COLS] for _ in METRICS]
for j, (sp, nc, df, _, _) in enumerate(COLS):
    row = col(df, sp, nc)
    rr = col(RET, sp, nc) if RET is not None else None
    for i, (k, _) in enumerate(METRICS):
        v = np.nan
        if row is not None and k in row.index and pd.notna(row[k]):
            v = float(row[k])
        if np.isnan(v) and rr is not None and k in rr.index and pd.notna(rr[k]):
            v = float(rr[k])
        if np.isnan(v):
            TXT[i][j] = ""
        elif not (-0.5 <= v <= 1.5):
            TXT[i][j] = "n.d."            # negative control already near-perfect -> DRF undefined
        else:
            M[i, j] = v
            TXT[i][j] = f"{v:.2f}"

apply_figure_style(sizes=(8, 7, 6))
fig = plt.figure(figsize=(7.4, 4.9))
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 0.88], wspace=0.44)
ax = fig.add_subplot(gs[0, 0])
im = ax.imshow(np.ma.masked_invalid(M), cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(COLS)))
ax.set_xticklabels([c[3] for c in COLS], fontsize=6)
ax.set_yticks(range(len(METRICS)))
ax.set_yticklabels([m[1] for m in METRICS], fontsize=6)
for i in range(len(METRICS)):
    for j in range(len(COLS)):
        t = TXT[i][j]
        if not t:
            continue
        light = (not np.isnan(M[i, j])) and M[i, j] < 0.55
        ax.text(j, i, t, ha="center", va="center", fontsize=5.6,
                color="white" if light else "black")
for x in (1.5, 3.5):
    ax.axvline(x, color="white", lw=2.2)
ax.text(0.5, -1.05, "anchored\ndataset mean", ha="center", va="bottom", fontsize=5.8, color=META_GREY)
ax.text(2.5, -1.05, "anchored\ncytokine mean", ha="center", va="bottom", fontsize=5.8, color=META_GREY)
ax.text(4.5, -1.05, "raw dataset mean\n(confounded)", ha="center", va="bottom", fontsize=5.8, color=META_GREY)
ax.set_title("Dynamic range fraction by metric, feature space\nand negative control", loc="left", pad=22)
set_frame(ax, "none")
cb = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.02)
cb.set_label("dynamic range fraction (1 = metric separates\npositive from negative control)", fontsize=6)
cb.ax.tick_params(labelsize=5.6)

bx = fig.add_subplot(gs[0, 1])
ORD = ["0", "1-4", "5-9", "10-24", "25-49", "50-99", "100-199", "200-399", "400+"]
CLR = {"regulon": "#1b4f9c", "gene": "#a93226"}
MK = {"regulon": "o", "gene": "s"}
for sp in ("regulon", "gene"):
    d = B[B.space == sp].set_index("sig_bin").reindex(ORD)
    x = np.arange(len(ORD))
    bx.plot(x, d.DRF_WMSE.values, "-", marker=MK[sp], color=CLR[sp], lw=1.4, ms=3.6)
    bx.plot(x, d.DRF_SignAgree_all.values, "--", marker=MK[sp], color=CLR[sp], lw=1.2, ms=3.0,
            mfc="white")
bx.set_xticks(np.arange(len(ORD)))
bx.set_xticklabels(ORD, rotation=45, ha="right", fontsize=5.8)
bx.set_xlabel("significant features per condition")
bx.set_ylabel("dynamic range fraction")
bx.set_ylim(-0.03, 1.05)
bx.set_title("Dynamic range fraction versus the number of\nsignificant features per condition", loc="left", pad=22)
set_frame(bx, "open")
h = [plt.Line2D([], [], color=CLR["regulon"], marker="o", ms=3.6, lw=1.4, label="TF activity (666)"),
     plt.Line2D([], [], color=CLR["gene"], marker="s", ms=3.6, lw=1.4, label="gene (2,000)"),
     plt.Line2D([], [], color="0.35", ls="-", lw=1.4, label="weighted MSE"),
     plt.Line2D([], [], color="0.35", ls="--", lw=1.2, label="sign agreement, all features")]
bx.legend(handles=h, loc="upper left", fontsize=5.8, frameon=False, labelspacing=0.75,
          handletextpad=0.5, borderaxespad=0.2)
panel_letter(ax, "a"); panel_letter(bx, "b")
fig.text(0.012, 0.012,
         "Positive control: technical duplicate (half a condition's cells predicting the other half). "
         "n = 1,437 held-out-donor conditions.\nPanel b uses the raw dataset mean. "
         "n.d.: negative control already near-perfect, so the dynamic range collapses.",
         fontsize=5.4, color=META_GREY, va="bottom")
fig.subplots_adjust(left=0.235, right=0.96, top=0.895, bottom=0.235)
fig.savefig("drf_heatmap.png", dpi=300)
print("saved")
