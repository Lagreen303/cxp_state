#!/usr/bin/env python
"""All 666 regulon response vectors, observed / model / baselines, on one colour scale.

Rows are the 666 regulons, ordered once by hierarchical clustering of the OBSERVED
matrix and reused in every panel so the panels are directly comparable.  Columns are
the 1,619 held-out conditions, blocked by cell type.  Runs on Iridis; writes the PNG
next to this script.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist

BD = Path(__file__).resolve().parent
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
DT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
          "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
          "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
mpl.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white",
                     "savefig.facecolor": "white"})
GREY = "#6e6e6e"

d = np.load(DT, allow_pickle=True); b = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
CT, CY = d["cell_types"].astype(str), d["cytokines"].astype(str)
nC, nK, nF = REAL.shape
VALID = np.isfinite(REAL).all(2) & np.isfinite(PRED).all(2)

PANELS = [("observed", REAL), ("matched training lookup", b["matched_lookup"]),
          ("CxP model", PRED), ("additive", b["additive"]),
          ("cytokine mean", np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF))),
          ("cell-type mean", np.broadcast_to(b["celltype_mean"][:, None], (nC, nK, nF)))]

def flat(T):
    return np.asarray(T, dtype=np.float64).reshape(nC * nK, nF)[VALID.ravel()].T   # (nF, cond)

Mobs = flat(REAL)
Z = (Mobs - Mobs.mean(1, keepdims=True)) / (Mobs.std(1, keepdims=True) + 1e-9)
order = leaves_list(linkage(pdist(Z, metric="correlation"), method="average"))
print(f"clustered {len(order)} regulons over {Mobs.shape[1]} conditions", flush=True)

# column order: cell type block, cytokine within block
ci = np.repeat(np.arange(nC), nK)[VALID.ravel()]
ki = np.tile(np.arange(nK), nC)[VALID.ravel()]
corder = np.lexsort((ki, ci))
bounds = np.searchsorted(ci[corder], np.arange(nC + 1))

vmax = float(np.nanpercentile(np.abs(Mobs), 99))
print(f"colour limit +/- {vmax:.3f}", flush=True)
fig, axs = plt.subplots(2, 3, figsize=(15.0, 8.6))
for ax, (name, T) in zip(axs.ravel(), PANELS):
    Mx = flat(T)[np.ix_(order, corder)]
    im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest")
    for x in bounds[1:-1]:
        ax.axvline(x, color="k", lw=0.25, alpha=0.5)
    ax.set_title(name, fontsize=9.5, pad=5)
    ax.set_yticks([]); ax.set_xticks((bounds[:-1] + bounds[1:]) / 2)
    ax.set_xticklabels([t.replace("B Intermediate_Memory", "B Int/Mem") for t in CT],
                       rotation=90, fontsize=4.6)
    ax.set_ylabel("666 regulons" if name in ("observed", "additive") else "", fontsize=8)
cb = fig.colorbar(im, ax=axs, fraction=0.016, pad=0.012)
cb.set_label("mean response per cell type (delta versus control)", fontsize=8)
cb.ax.tick_params(labelsize=7)
fig.text(0.008, 0.99, "Regulon response vectors, held-out donors: observed, model and baselines",
         fontsize=11.5, va="top")
fig.text(0.008, 0.962, "Rows ordered once by hierarchical clustering of the observed matrix and reused in every panel; "
         "columns are the 1,619 conditions blocked by cell type; one shared colour scale.",
         fontsize=8, color=GREY, va="top")
for ax, lt in zip(axs.ravel(), "abcdef"):
    ax.text(-0.035, 1.08, lt, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top")
fig.subplots_adjust(left=0.045, right=0.90, top=0.905, bottom=0.085, wspace=0.09, hspace=0.30)
fig.savefig(BD / "figure_response_heatmaps.png", dpi=130)
np.save(BD / "heatmap_row_order.npy", np.asarray(b["regulons"]).astype(str)[order])
print("wrote figure_response_heatmaps.png")
