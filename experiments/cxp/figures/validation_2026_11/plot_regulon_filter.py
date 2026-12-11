#!/usr/bin/env python
"""Flow chart + size distribution for the CollecTRI 1,185 -> 666 regulon filter.

Input : collectri_666_provenance.csv (per-regulon target count, universe coverage)
        cxp_baseline_fits.npz        (the authoritative 666 regulon names)
Output: figure_regulon_filter.png

Panel a states the flow and the headline: 43.8% of regulons removed costs 3.8% of the
annotated TF-gene interactions. Panel b shows the retained/dropped target-count
distributions on a log axis.

NOTE: the step is labelled "intersect with the measured Parse gene universe" and NOT
with the min_member_coverage 0.5 threshold, because that threshold applied to
canonical_genes.parse10m.protein_coding.tsv retains 1,165 regulons, not 666. The 666 is
fixed in outputs/shared/score_cache/collectri/n150000_s42/meta.json.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/.cache/mpl")
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd

P = pd.read_csv("collectri_666_provenance.csv")
names = set(str(x) for x in np.load("cxp_baseline_fits.npz", allow_pickle=True)["regulons"])
P["in666"] = P.regulon.isin(names)
assert int(P.in666.sum()) == 666, int(P.in666.sum())
K, Dp = P[P.in666], P[~P.in666]
BLUE, GREY, DARK = "#1b4f9c", "#b0b0b0", "#333333"
plt.rcParams.update({"font.size": 8, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(7.3, 3.5))
gs = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.30)
ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

def box(x, y, w, h, title, lines, fc, ec):
    ax.add_patch(mpl.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
                                            facecolor=fc, edgecolor=ec, lw=1.1, zorder=3))
    ax.text(x+w/2, y+h-0.42, title, ha="center", va="top", fontsize=6.4,
            color="#111111", fontweight="bold", zorder=4)
    ax.text(x+w/2, y+h-1.05, "\n".join(lines), ha="center", va="top", fontsize=5.6,
            color="#111111", zorder=4, linespacing=1.5)

box(1.1, 7.6, 7.8, 2.1, "CollecTRI, as installed",
    [f"{len(P):,} TF regulons \u00b7 {int(P.n_members.sum()):,} signed TF\u2013gene interactions",
     f"median {P.n_members.median():.0f} annotated targets per regulon"], "#eef2f8", "#8aa9cc")
ax.plot([5.0, 5.0], [7.42, 6.15], color=DARK, lw=1.2, zorder=2)
ax.plot([2.6, 7.4], [6.15, 6.15], color=DARK, lw=1.2, zorder=2)
for xx in (2.6, 7.4):
    ax.annotate("", xy=(xx, 5.02), xytext=(xx, 6.15),
                arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.2))
ax.text(5.28, 6.80, "intersect with the measured\nParse gene universe", ha="left", va="center",
        fontsize=5.3, color=DARK, linespacing=1.45, zorder=4)
pk = 100 * len(K) / len(P); ik = 100 * K.n_members.sum() / P.n_members.sum()
box(0.15, 1.5, 4.55, 3.4, "Scoreable \u2014 retained",
    [f"{len(K):,} regulons  ({pk:.1f}%)", f"{int(K.n_members.sum()):,} interactions  ({ik:.1f}%)",
     f"median {K.n_members.median():.1f} targets", f"minimum {int(K.n_members.min())} targets"],
    "#dbe5f3", BLUE)
box(5.35, 1.5, 4.5, 3.4, "Too few targets \u2014 dropped",
    [f"{len(Dp):,} regulons  ({100-pk:.1f}%)",
     f"{int(Dp.n_members.sum()):,} interactions  ({100-ik:.1f}%)",
     f"median {Dp.n_members.median():.0f} targets",
     f"{100*(Dp.n_members<=3).mean():.0f}% have \u2264 3 targets"], "#f0f0f0", "#9a9a9a")
ax.text(5.0, 0.72, f"{100-pk:.1f}% of regulons removed costs {100-ik:.1f}% of the annotated interactions",
        ha="center", va="center", fontsize=6.2, color=BLUE, fontweight="bold")
ax.text(-0.06, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold",
        ha="left", va="bottom")

ax2 = fig.add_subplot(gs[0, 1])
bins = np.logspace(0, np.log10(P.n_members.max()+1), 26)
ax2.hist(K.n_members, bins=bins, color=BLUE, alpha=0.85, label=f"retained ({len(K)})", zorder=3)
ax2.hist(Dp.n_members, bins=bins, color=GREY, alpha=0.9, label=f"dropped ({len(Dp)})", zorder=2)
ax2.set_xscale("log"); ax2.set_xlabel("Annotated targets per regulon"); ax2.set_ylabel("Regulons")
ax2.axvline(int(K.n_members.min()), color=DARK, lw=0.9, ls=(0, (3, 2)), zorder=5)
ax2.text(4.5, ax2.get_ylim()[1]*0.74,
         f"smallest retained\nregulon: {int(K.n_members.min())} targets",
         fontsize=5.4, color=DARK, ha="left", va="top", linespacing=1.4)
ax2.set_xticks([1, 3, 10, 30, 100, 300, 1000])
ax2.set_xticklabels(["1", "3", "10", "30", "100", "300", "1k"])
ax2.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.1, handletextpad=0.5)
ax2.set_title("Dropped regulons are the small ones", loc="left", pad=4, fontsize=6.6)
ax2.text(-0.18, 1.02, "b", transform=ax2.transAxes, fontsize=10, fontweight="bold",
         ha="left", va="bottom")
fig.subplots_adjust(left=0.035, right=0.985, top=0.90, bottom=0.145)
fig.savefig("figure_regulon_filter.png", dpi=300)
print("wrote figure_regulon_filter.png")
