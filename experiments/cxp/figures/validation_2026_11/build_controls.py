#!/usr/bin/env python
"""Positive and negative controls for the calibration framework, internal task, both spaces.

Produces, per feature space:
  test2 (held-out context), using the SAME half-split recorded by build_de_layer.py
    mu_gt[ct, cy, F]   ground-truth half mean           -> y (scores perfectly)
    mu_td[ct, cy, F]   technical-duplicate half mean    -> positive control input
    mu_ctrl[ct, half, F]  PBS mean per half             -> control baseline
    n_gt, n_td         cell counts, so conditions too small to split can be dropped
  train2 (training context)
    mu_train[ct, cy, F]   per-condition mean            -> source of both negative controls
      N1 dataset mean  = mean over ALL training conditions, equal weight each (their eq. 2)
      N2 cytokine mean = mean over training cell types for that cytokine
    mu_train_ctrl[ct, F]  training PBS mean
Outputs: controls_<space>_internal.npz
"""
import h5py, numpy as np, scipy.sparse as sp

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
REG_TE = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_test2.h5ad"
REG_TR = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_train2.h5ad"
GENE = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/shared/parse_atlas_state_hvg2000.h5ad"
TEST2 = {"Donor7", "Donor8", "Donor9"}
TRAIN2 = {"Donor1","Donor2","Donor3","Donor4","Donor5","Donor6","Donor10","Donor11","Donor12"}
CTRL = "PBS"
B = 300_000

def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
        return cats[g["codes"][:]]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]])

def group_means(path, dense, donors, feat_n, ct_list, cy_list, half=None, half_ct=None, half_cy=None):
    """Stream `path`, return sums/counts keyed by (cell_type, cytokine[, half])."""
    ti = {t: i for i, t in enumerate(ct_list)}; ci = {k: i for i, k in enumerate(cy_list)}
    nH = 2 if half is not None else 1
    sums = np.zeros((len(ct_list), len(cy_list), nH, feat_n), dtype=np.float64)
    cnts = np.zeros((len(ct_list), len(cy_list), nH), dtype=np.int64)
    with h5py.File(path, "r") as f:
        ct = np.char.replace(cat(f, "cell_type").astype(str), "/", "_")
        cy = cat(f, "cytokine"); dn = cat(f, "donor")
        keep = np.isin(dn, list(donors))
        if half is not None:
            # align the recorded split to this file's row order
            assert len(half) == int(keep.sum()), (len(half), int(keep.sum()))
            hfull = np.full(len(ct), -1, np.int8); hfull[np.where(keep)[0]] = half
        n = len(ct); X = f["X"]
        for s in range(0, n, B):
            e = min(s + B, n)
            sel = np.where(keep[s:e])[0]
            if sel.size == 0: continue
            if dense:
                blk = np.asarray(X[s:e], dtype=np.float64)[sel]
            else:
                p0, p1 = int(X["indptr"][s]), int(X["indptr"][e])
                blk = sp.csr_matrix((X["data"][p0:p1], X["indices"][p0:p1],
                                     X["indptr"][s:e+1] - p0), shape=(e - s, feat_n))[sel]
                blk = np.asarray(blk.todense())
            gct = ct[s:e][sel]; gcy = cy[s:e][sel]
            gh = hfull[s:e][sel] if half is not None else np.zeros(len(sel), np.int8)
            for t in np.unique(gct):
                if t not in ti: continue
                for k in np.unique(gcy[gct == t]):
                    if k not in ci: continue
                    for h in range(nH):
                        m = (gct == t) & (gcy == k) & (gh == h)
                        if m.any():
                            sums[ti[t], ci[k], h] += blk[m].sum(axis=0)
                            cnts[ti[t], ci[k], h] += int(m.sum())
            print(f"    {e}/{n}", flush=True)
    return sums, cnts

for space, te_path, tr_path, dense in (("regulon", REG_TE, REG_TR, True), ("gene", GENE, GENE, False)):
    sp_split = np.load(f"{D}/split_{space}_internal.npz", allow_pickle=True)
    half = sp_split["half"]
    de = np.load(f"{D}/de_{space}_internal.npz", allow_pickle=True)
    ct_list = [str(x) for x in de["cell_types"]]
    cy_list = [str(x) for x in de["cytokines"]] + [CTRL]
    feat = [str(x) for x in de["features"]]; nF = len(feat)
    print(f"[{space}] test2 means", flush=True)
    s_te, c_te = group_means(te_path, dense, TEST2, nF, ct_list, cy_list, half=half)
    print(f"[{space}] train2 means", flush=True)
    s_tr, c_tr = group_means(tr_path, dense, TRAIN2, nF, ct_list, cy_list)
    mu_te = np.where(c_te[..., None] > 0, s_te / np.maximum(c_te, 1)[..., None], np.nan)
    mu_tr = np.where(c_tr[..., None] > 0, s_tr / np.maximum(c_tr, 1)[..., None], np.nan)
    ic = cy_list.index(CTRL)
    np.savez_compressed(
        f"{D}/controls_{space}_internal.npz",
        cell_types=np.array(ct_list), cytokines=np.array(cy_list[:-1]), features=np.array(feat),
        mu_gt=mu_te[:, :-1, 0, :], mu_td=mu_te[:, :-1, 1, :],
        n_gt=c_te[:, :-1, 0], n_td=c_te[:, :-1, 1],
        mu_ctrl_gt=mu_te[:, ic, 0, :], mu_ctrl_td=mu_te[:, ic, 1, :],
        mu_train=mu_tr[:, :-1, 0, :], n_train=c_tr[:, :-1, 0],
        mu_train_ctrl=mu_tr[:, ic, 0, :],
    )
    ok = (c_te[:, :-1, 0] >= 10) & (c_te[:, :-1, 1] >= 10)
    print(f"[{space}] conditions with >=10 cells in BOTH halves: {int(ok.sum())}/{ok.size}", flush=True)
    print(f"[{space}] median cells per half: gt {np.median(c_te[:, :-1, 0]):.0f} "
          f"td {np.median(c_te[:, :-1, 1]):.0f}", flush=True)
print("DONE")
