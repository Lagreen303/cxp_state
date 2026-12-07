#!/usr/bin/env python
"""Differential-feature layer for the calibration framework, both spaces, internal task.

For every condition = (cell type, cytokine) in the HELD-OUT context (test2 donors):
  - split its cells at random into a ground-truth half and a technical-duplicate half
    (fixed seed, recorded), per Miller et al. "Technical duplicate"
  - run DE on EACH half separately, vs rest = the other 89 cytokines' cells of the SAME
    cell type and SAME half (control/PBS excluded from the reference, per their choice to
    use "all other perturbed cells as the reference instead of the control population")
  - TD-half p-values  -> alpha = 1 - p_adj for the interpolated duplicate
  - GT-half scores    -> weights for WMSE / WMAE / weighted R2-delta
Keeping the two halves separate is what prevents evaluation weights leaking into the
positive control.

Outputs (per space): de_<space>_internal.npz with
  scores_gt, pvals_gt, scores_td, pvals_td   each (n_ct, n_cy, n_feat)
  split_index.npz: per-cell half assignment, so the controls can be rebuilt identically
"""
import h5py, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad, scanpy as sc, json, sys

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
REG = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_test2.h5ad"
GENE = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/shared/parse_atlas_state_hvg2000.h5ad"
TEST2 = {"Donor7", "Donor8", "Donor9"}
CTRL = "PBS"
SEED = 20261202
sc.settings.verbosity = 0

def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
        return cats[g["codes"][:]]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]])

def load(space):
    if space == "regulon":
        with h5py.File(REG, "r") as f:
            vk = f["var"].attrs.get("_index", "_index")
            feat = np.array([x.decode() for x in f["var"][vk][:]])
            ct = np.char.replace(cat(f, "cell_type").astype(str), "/", "_")
            cy = cat(f, "cytokine"); dn = cat(f, "donor")
            keep = np.isin(dn, list(TEST2))
            X = np.asarray(f["X"][:], dtype=np.float32)[keep]
        return X, feat, ct[keep], cy[keep]
    with h5py.File(GENE, "r") as f:
        vk = f["var"].attrs.get("_index", "_index")
        feat = np.array([x.decode() for x in f["var"][vk][:]])
        ct = np.char.replace(cat(f, "cell_type").astype(str), "/", "_")
        cy = cat(f, "cytokine"); dn = cat(f, "donor")
        keep = np.isin(dn, list(TEST2))
        idx = np.where(keep)[0]
        Xi, Xp, Xd = f["X"]["indices"], f["X"]["indptr"], f["X"]["data"]
        blocks, B = [], 400_000
        for s in range(0, len(ct), B):
            e = min(s + B, len(ct))
            sel = np.where(keep[s:e])[0]
            if sel.size == 0: continue
            p0, p1 = int(Xp[s]), int(Xp[e])
            blk = sp.csr_matrix((Xd[p0:p1], Xi[p0:p1], Xp[s:e+1] - p0), shape=(e - s, len(feat)))[sel]
            blocks.append(blk)
        X = sp.vstack(blocks).tocsr()
    return X, feat, ct[keep], cy[keep]

for space in ("regulon", "gene"):
    X, feat, ct, cy = load(space)
    cell_types = np.array(sorted(set(ct.tolist())))
    cytokines = np.array(sorted(set(cy.tolist()) - {CTRL}))
    nT, nC, nF = len(cell_types), len(cytokines), len(feat)
    print(f"[{space}] cells {X.shape[0]} feat {nF} cell_types {nT} cytokines {nC}", flush=True)
    rng = np.random.default_rng(SEED)
    half = np.zeros(len(ct), dtype=np.int8)        # 0 = ground truth, 1 = technical duplicate
    for t in cell_types:
        for k in np.concatenate([cytokines, [CTRL]]):
            m = np.where((ct == t) & (cy == k))[0]
            if m.size == 0: continue
            perm = rng.permutation(m.size)
            half[m[perm[: m.size // 2]]] = 1
    out = {h: {"scores": np.full((nT, nC, nF), np.nan, np.float32),
               "pvals": np.full((nT, nC, nF), np.nan, np.float32)} for h in (0, 1)}
    for ti, t in enumerate(cell_types):
        for h in (0, 1):
            m = (ct == t) & (half == h) & (cy != CTRL)
            if m.sum() < 50: continue
            sub = X[m] if sp.issparse(X) else X[m]
            A = ad.AnnData(sp.csr_matrix(sub) if not sp.issparse(sub) else sub,
                           obs=pd.DataFrame({"cy": pd.Categorical(cy[m])}),
                           var=pd.DataFrame(index=feat))
            if not sp.issparse(sub):
                A.X = np.asarray(sub)
            present = [k for k in cytokines if (A.obs.cy == k).sum() >= 3]
            if not present: continue
            sc.tl.rank_genes_groups(A, "cy", groups=present, reference="rest",
                                    method="wilcoxon", pts=False)
            r = A.uns["rank_genes_groups"]
            fpos = {g: i for i, g in enumerate(feat)}
            cpos = {k: i for i, k in enumerate(cytokines)}
            for k in present:
                names = np.asarray(r["names"][k]); sc_ = np.asarray(r["scores"][k])
                pv = np.asarray(r["pvals_adj"][k])
                col = np.array([fpos[g] for g in names])
                out[h]["scores"][ti, cpos[k], col] = sc_
                out[h]["pvals"][ti, cpos[k], col] = pv
        print(f"  [{space}] {t} done", flush=True)
    np.savez_compressed(f"{D}/de_{space}_internal.npz",
                        cell_types=cell_types, cytokines=cytokines, features=feat,
                        scores_gt=out[0]["scores"], pvals_gt=out[0]["pvals"],
                        scores_td=out[1]["scores"], pvals_td=out[1]["pvals"],
                        seed=SEED)
    np.savez_compressed(f"{D}/split_{space}_internal.npz", half=half, cell_type=ct, cytokine=cy, seed=SEED)
    sig = (out[0]["pvals"] < 0.05)
    n_sig = np.nansum(sig, axis=2)
    print(f"[{space}] significant features per condition (GT half): "
          f"median {np.median(n_sig[n_sig > 0]):.1f}  mean {np.mean(n_sig):.1f}  "
          f"max {n_sig.max():.0f}  conditions with 0: {int((n_sig == 0).sum())}/{nT*nC}", flush=True)
    del X
print("DONE")
