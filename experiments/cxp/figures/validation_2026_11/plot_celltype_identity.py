#!/usr/bin/env python
"""Render the canonical lineage TF identity heatmap (CxP representation, control cells).

Input : celltype_identity_z.csv, celltype_identity_tfs.csv (resource_identity_stats.py)
Output: figure_celltype_identity_tfs.png
Rows are the pre-specified lineage rubric grouped by compartment; columns the 18 Parse
cell types. Colour is regulon activity z-scored across cell types in PBS control cells.
Black outline marks the cell type(s) where the TF is expected to be high; the marker
after each TF name says whether its own argmax cell type matched.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLCONFIGDIR", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/.cache/mpl")
import matplotlib; matplotlib.use("Agg")
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np, pandas as pd

Zl = pd.read_csv("celltype_identity_z.csv"); H = pd.read_csv("celltype_identity_tfs.csv")
CTO = ["CD14 Mono","CD16 Mono","cDC","pDC","B Naive","B Intermediate_Memory","Plasmablast",
       "CD4 Naive","CD4 Memory","Treg","CD8 Naive","CD8 Memory","MAIT","NKT","NK",
       "NK CD56bright","ILC","HSPC"]
GROUPS = [("Myeloid / DC", ["SPI1","CEBPA","CEBPB","CEBPD","IRF8","TCF4"]),
          ("B lineage", ["PAX5","EBF1","TCF3"]), ("Plasmablast", ["PRDM1","XBP1","IRF4"]),
          ("Naive T", ["TCF7","LEF1","KLF2","FOXO1"]), ("Treg", ["FOXP3","IKZF2"]),
          ("NK / cytotoxic", ["TBX21","EOMES","ID2","RUNX3"]),
          ("Innate-like T / ILC", ["RORC","ZBTB16","GATA3"]),
          ("HSPC", ["GATA1","GATA2","TAL1","MYB","KLF1"])]
DOT, RING, GREY = "\u25cf", "\u25cb", "#8a8a8a"
plt.rcParams.update({"font.size": 8, "figure.dpi": 300})
present = set(Zl.tf)
order = [t for _, ts in GROUPS for t in ts if t in present]
M = Zl.pivot(index="tf", columns="cell_type", values="z").reindex(index=order)[CTO]
E = Zl.pivot(index="tf", columns="cell_type", values="expected").reindex(index=order)[CTO]
hits = dict(zip(H.tf, H.hit_top1))
vmax = float(np.nanmax(np.abs(M.values)))
fig, ax = plt.subplots(figsize=(7.4, 6.0))
im = ax.imshow(M.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if bool(E.values[i, j]):
            ax.add_patch(mpl.patches.Rectangle((j-0.5, i-0.5), 1, 1, fill=False,
                                               edgecolor="#111111", lw=1.3, zorder=5))
ax.set_xticks(range(len(CTO)))
ax.set_xticklabels([c.replace("B Intermediate_Memory", "B Int. Memory") for c in CTO],
                   rotation=45, ha="right", rotation_mode="anchor", fontsize=5.8)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([t + "  " + (DOT if hits.get(t) else RING) for t in order], fontsize=5.8)
# second tier on the y axis: compartment brackets with labels
TR = ax.get_yaxis_transform()
XB, XT = -0.135, -0.150
row = 0
for gname, ts in GROUPS:
    mem = [t for t in ts if t in present]
    if not mem: continue
    lo, hi = row, row + len(mem) - 1
    ax.plot([XB, XB], [lo - 0.38, hi + 0.38], transform=TR, color="#555555",
            lw=1.0, clip_on=False, zorder=6)
    for yy in (lo - 0.38, hi + 0.38):
        ax.plot([XB, XB + 0.012], [yy, yy], transform=TR, color="#555555",
                lw=1.0, clip_on=False, zorder=6)
    ax.text(XT, (lo + hi) / 2, gname, transform=TR, ha="right", va="center",
            fontsize=6.0, color="#111111", clip_on=False)
    if hi + 1 < len(order):
        ax.axhline(hi + 0.5, color="#ffffff", lw=1.6)
    row = hi + 1
ax.set_xlim(-0.5, len(CTO)-0.5); ax.set_ylim(len(order)-0.5, -0.5)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.022, pad=0.02)
cb.set_label("Regulon activity, z across cell types", fontsize=6.0); cb.ax.tick_params(labelsize=5.4)
ax.set_title("Canonical lineage transcription factor regulons in the CxP representation, unstimulated cells",
             loc="left", pad=8, fontsize=7.0)
fig.text(0.005, 0.004, "black outline = cell type where the TF is expected to be high \u00b7 "
         + DOT + " highest cell type matches expectation, " + RING + " it does not",
         fontsize=5.2, color=GREY, ha="left", va="bottom")
fig.text(0.995, 0.004, "PBS control cells \u00b7 Parse atlas training donors \u00b7 z across the 18 cell types",
         fontsize=5.2, color=GREY, ha="right", va="bottom")
fig.subplots_adjust(left=0.235, right=0.945, top=0.915, bottom=0.185)
fig.savefig("figure_celltype_identity_tfs.png", dpi=300)
print("wrote figure_celltype_identity_tfs.png")
