#!/usr/bin/env python
"""Detectable movement per condition in each feature space, and how metric
calibration depends on it.

a: empirical cumulative distribution of significant features per condition,
   expressed as a percentage of each panel so 666 and 2,000 are comparable.
b: dynamic range fraction against the number of significant features, with the
   share of conditions falling in each bin drawn behind the curves.

Inputs : sig_counts.csv (per-space value counts of n_sig), drf_by_sigbin.csv
Output : signal_vs_calibration.png
"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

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
            [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
        elif style == "open":
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    def panel_letter(ax, letter, case="lower"):
        ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontweight="bold",
                fontsize=11, ha="right", va="bottom")

NF = {"regulon": 666, "gene": 2000}
CLR = {"regulon": "#1b4f9c", "gene": "#a93226"}
LBL = {"regulon": "TF activity (666 regulons)", "gene": "gene (2,000 HVG)"}
MK = {"regulon": "o", "gene": "s"}

S = pd.read_csv("sig_counts.csv", header=None, names=["space", "n_sig", "count"])
S = S[S.space.isin(NF)].astype({"n_sig": int, "count": int})
B = pd.read_csv("drf_by_sigbin.csv")

apply_figure_style(sizes=(8, 7, 6))
fig = plt.figure(figsize=(7.2, 3.3))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.08], wspace=0.34)

# ---- panel a: ECDF of detectable movement -----------------------------------
ax = fig.add_subplot(gs[0, 0])
stats = {}
for sp, g in S.groupby("space"):
    g = g.sort_values("n_sig")
    v = np.repeat(g.n_sig.values, g["count"].values).astype(float)
    pct = 100.0 * v / NF[sp]
    x = np.sort(pct)
    y = 100.0 * np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", color=CLR[sp], lw=1.6, label=LBL[sp])
    med = float(np.median(pct))
    stats[sp] = dict(n=len(v), med_pct=med, med_n=float(np.median(v)),
                     zero=100.0 * (v == 0).mean())
    ax.plot([med], [50], marker=MK[sp], color=CLR[sp], ms=5, mec="white", mew=0.7, zorder=5)
ax.axhline(50, color=META_GREY, lw=0.6, ls=":", zorder=0)
ax.set_xscale("symlog", linthresh=0.05)
ax.set_xlim(-0.01, 100)
ax.set_xticks([0, 0.1, 1, 10, 100])
ax.set_xticklabels(["0", "0.1", "1", "10", "100"])
ax.set_ylim(0, 101)
ax.set_xlabel("significant features per condition (% of panel)")
ax.set_ylabel("conditions at or below (%)")
ax.set_title("Distribution of detectable movement\nper condition", loc="left", pad=8)
set_frame(ax, "open")
for sp, dy in (("regulon", 10), ("gene", -16)):
    s = stats[sp]
    ax.annotate(f"median {s['med_n']:.0f}/{NF[sp]} = {s['med_pct']:.2f}%",
                xy=(s["med_pct"], 50), xytext=(0, dy), textcoords="offset points",
                fontsize=5.8, color=CLR[sp], ha="center")
ax.legend(loc="upper left", fontsize=5.8, frameon=False, handletextpad=0.6,
          labelspacing=0.6, borderaxespad=0.2)

# ---- panel b: calibration against signal, with exposure behind --------------
bx = fig.add_subplot(gs[0, 1])
ORD = ["0", "1-4", "5-9", "10-24", "25-49", "50-99", "100-199", "200-399", "400+"]
xg = np.arange(len(ORD))
tw = bx.twinx()
W = 0.38
for i, sp in enumerate(("regulon", "gene")):
    d = B[B.space == sp].set_index("sig_bin").reindex(ORD)
    share = 100.0 * d.n.values / d.n.sum()
    tw.bar(xg + (i - 0.5) * W, share, width=W, color=CLR[sp], alpha=0.16,
           edgecolor="none", zorder=0)
tw.set_ylim(0, 100)
tw.set_ylabel("conditions in bin (%)", color=META_GREY)
tw.tick_params(axis="y", colors=META_GREY, labelsize=6)
tw.spines["top"].set_visible(False)
for sp in ("regulon", "gene"):
    d = B[B.space == sp].set_index("sig_bin").reindex(ORD)
    bx.plot(xg, d.DRF_WMSE.values, "-", marker=MK[sp], color=CLR[sp], lw=1.5, ms=3.6, zorder=3)
    bx.plot(xg, d.DRF_SignAgree_all.values, "--", marker=MK[sp], color=CLR[sp], lw=1.2,
            ms=3.0, mfc="white", zorder=3)
bx.set_zorder(tw.get_zorder() + 1); bx.patch.set_visible(False)
bx.set_xticks(xg); bx.set_xticklabels(ORD, rotation=45, ha="right", fontsize=5.8)
bx.set_xlabel("significant features per condition")
bx.set_ylabel("dynamic range fraction")
bx.set_ylim(-0.03, 1.05)
bx.set_title("Calibration against signal strength\n(bars: share of conditions)", loc="left", pad=8)
set_frame(bx, "open")
h = [plt.Line2D([], [], color="0.35", ls="-", lw=1.5, label="weighted MSE"),
     plt.Line2D([], [], color="0.35", ls="--", lw=1.2, label="sign agreement, all features")]
bx.legend(handles=h, loc="upper left", fontsize=5.8, frameon=False,
          handletextpad=0.6, labelspacing=0.6, borderaxespad=0.2)
panel_letter(ax, "a"); panel_letter(bx, "b")
fig.text(0.012, 0.012,
         f"n = {stats['regulon']['n']:,} held-out-donor conditions with at least 10 cells in both halves; "
         "differential activity vs rest, p_adj < 0.05.\n"
         f"Conditions with no significant feature: TF activity {stats['regulon']['zero']:.1f}%, "
         f"gene {stats['gene']['zero']:.1f}% (plotted at 0 on panel a).",
         fontsize=5.4, color=META_GREY, va="bottom")
fig.subplots_adjust(left=0.085, right=0.915, top=0.84, bottom=0.30)
fig.savefig("signal_vs_calibration.png", dpi=300)
print({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in stats.items()})
