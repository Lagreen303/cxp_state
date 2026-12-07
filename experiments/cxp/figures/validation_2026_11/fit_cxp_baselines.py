#!/usr/bin/env python
"""Fit CxP pathway-space simple baselines on INTERNAL TRAINING DONORS ONLY (train2).

Streams the 666-regulon CollecTRI score matrix for the 9 training donors and
accumulates per-(cell_type, cytokine) mean profiles, then derives five baselines.
No test2 and no external data is read here.
"""
import h5py, numpy as np, json, sys

TRAIN = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_train2.h5ad"
OUT   = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/cxp_baseline_fits.npz"
CTRL  = "PBS"
CHUNK = 200_000

def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = np.array([x.decode() for x in g["categories"][:]])
        return cats[g["codes"][:]]
    return np.array([x.decode() for x in g[:]])

with h5py.File(TRAIN, "r") as f:
    vkey = f["var"].attrs.get("_index", "_index")
    regulons = np.array([x.decode() for x in f["var"][vkey][:]])
    ct = cat(f, "cell_type"); cy = cat(f, "cytokine")
    cell_types = np.array(sorted(set(ct.tolist())))
    cytokines_all = np.array(sorted(set(cy.tolist())))
    ti = {t: i for i, t in enumerate(cell_types)}
    ci = {y: i for i, y in enumerate(cytokines_all)}
    ct_i = np.array([ti[x] for x in ct], dtype=np.int32)
    cy_i = np.array([ci[x] for x in cy], dtype=np.int32)
    nT, nC, nF = len(cell_types), len(cytokines_all), len(regulons)
    gidx = ct_i * nC + cy_i

    sums = np.zeros((nT * nC, nF), dtype=np.float64)
    cnts = np.zeros(nT * nC, dtype=np.int64)
    X = f["X"]
    n = X.shape[0]
    assert X.shape[1] == nF and n == len(ct)
    for s in range(0, n, CHUNK):
        e = min(s + CHUNK, n)
        blk = np.asarray(X[s:e], dtype=np.float64)
        g = gidx[s:e]
        np.add.at(cnts, g, 1)
        # bincount-based accumulation is far faster than np.add.at on 2-D
        for col in range(nF):
            sums[:, col] += np.bincount(g, weights=blk[:, col], minlength=nT * nC)
        if (s // CHUNK) % 5 == 0:
            print(f"  {e}/{n} rows", flush=True)

means = np.full((nT, nC, nF), np.nan)
cnts2 = cnts.reshape(nT, nC)
sums2 = sums.reshape(nT, nC, nF)
nzm = cnts2 > 0
means[nzm] = sums2[nzm] / cnts2[nzm][:, None]

k_ctrl = int(np.where(cytokines_all == CTRL)[0][0])
pert = np.array([i for i in range(nC) if i != k_ctrl])
cytokines = cytokines_all[pert]
# matched (cell_type x cytokine) training delta vs PBS of the same cell type
delta = means[:, pert, :] - means[:, k_ctrl, :][:, None, :]

cytokine_mean = np.nanmean(delta, axis=0)                 # (90, 666) cell-type agnostic
celltype_mean = np.nanmean(delta, axis=1)                 # (18, 666) cytokine agnostic
global_mean   = np.nanmean(delta, axis=(0, 1))            # (666,)
additive      = cytokine_mean[None, :, :] + celltype_mean[:, None, :] - global_mean[None, None, :]
no_change     = np.zeros_like(delta)

np.savez_compressed(
    OUT,
    cell_types=cell_types, cytokines=cytokines, regulons=regulons,
    n_cells=cnts2[:, pert], n_ctrl=cnts2[:, k_ctrl],
    control_mean=means[:, k_ctrl, :],
    matched_lookup=delta, cytokine_mean=cytokine_mean, celltype_mean=celltype_mean,
    additive=additive, no_change=no_change, global_mean=global_mean,
)
print(json.dumps({
    "out": OUT, "n_cells_total": int(cnts.sum()),
    "shape_matched": list(delta.shape),
    "finite_matched": int(np.isfinite(delta).all()),
    "median_abs_matched": round(float(np.median(np.abs(delta))), 5),
    "median_abs_cytokine_mean": round(float(np.median(np.abs(cytokine_mean))), 5),
    "median_abs_celltype_mean": round(float(np.median(np.abs(celltype_mean))), 5),
}, indent=1))
