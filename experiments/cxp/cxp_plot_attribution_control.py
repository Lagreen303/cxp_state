#!/usr/bin/env python3
"""Figure for the step 0.7 positive-control gate (attribution recovers the known cytokine)."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--indir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--panels", nargs="+", required=True,
               help="label:truth:title triples, e.g. kang_cxp:IFN-beta:'Kang (IFN-beta)'")
p.add_argument("--feature-names", nargs="+", default=None,
               help="per-panel name of the feature axis, e.g. '666 regulons' '907 shared genes'")
a = p.parse_args()

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "figure.dpi": 150})
fig, axes = plt.subplots(1, len(a.panels), figsize=(5.4 * len(a.panels), 4.6), constrained_layout=True)
axes = np.atleast_1d(axes)

feats = a.feature_names or ["666 regulons"] * len(a.panels)
if len(feats) != len(a.panels):
    raise SystemExit("--feature-names must give one entry per panel")
for ax, spec, feat in zip(axes, a.panels, feats):
    label, truth, title = spec.split(":", 2)
    d = pd.read_csv(Path(a.indir) / f"{label}_attribution.csv")
    s = pd.read_csv(Path(a.indir) / f"{label}_control_summary.csv").sort_values(
        ["scored", "rank"], ascending=[False, True])
    y = np.arange(len(s))[::-1]
    for yi, (_, r) in zip(y, s.iterrows()):
        o = d[(d.cell_type == r.cell_type) & (d.cytokine != truth)].rho.to_numpy()
        ax.plot([np.percentile(o, 2.5), np.percentile(o, 97.5)], [yi, yi],
                color="0.78", lw=4, solid_capstyle="butt", zorder=1)
        ax.scatter(o, np.full_like(o, yi) + np.random.default_rng(0).normal(0, 0.055, o.size),
                   s=2.2, color="0.55", alpha=0.45, zorder=2, linewidths=0)
        ax.scatter([r.rho_true], [yi], s=64, marker="D", zorder=4,
                   color="#C0392B" if r.scored else "#E8A29B",
                   edgecolor="black", linewidth=0.6)
        ax.text(ax.get_xlim()[1], yi, f"  #{int(r['rank'])}", va="center", fontsize=8,
                color="black" if r.scored else "0.5",
                fontweight="bold" if r["rank"] == 1 else "normal")
    ax.axvline(0, color="0.3", lw=0.7, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.cell_type}  ({int(r.n_ctrl)}/{int(r.n_stim)})" +
                        ("" if r.scored else " *") for _, r in s.iterrows()], fontsize=8)
    ax.set_xlabel(r"Spearman $\rho$(predicted $\Delta$, observed $\Delta$) over " + feat)
    ax.set_title(title)
    ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + 0.09 * np.ptp(ax.get_xlim()))

h = [plt.Line2D([], [], marker="D", ls="", color="#C0392B", mec="k", mew=0.6, ms=7,
                label="true cytokine (cell type scored)"),
     plt.Line2D([], [], marker="D", ls="", color="#E8A29B", mec="k", mew=0.6, ms=7,
                label="true cytokine (* arm < 50 cells, not scored)"),
     plt.Line2D([], [], marker="o", ls="", color="0.55", ms=4, label="other 89 cytokines (null)")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.055))
fig.suptitle("Positive control: in-silico attribution recovers the cytokine that was actually applied",
             fontsize=11, y=1.045)
fig.savefig(a.out, bbox_inches="tight")
print("wrote", a.out)
