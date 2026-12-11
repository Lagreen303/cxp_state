#!/usr/bin/env python
"""Reduced external version of the response decomposition.

Each external dataset carries ONE cytokine, so the cytokine main effect and the
cell-type x cytokine interaction are not separately identifiable.  What IS identifiable
is the split that matters for the baseline question: how much of the observed response is
a single response vector SHARED across cell types, and how much is cell-type SPECIFIC.
A cytokine-mean-style baseline can only ever reach the shared part.

Noise correction uses the same fixed half-split as the calibration: the shared and
specific components are estimated separately on the ground-truth and technical-duplicate
halves and correlated.

Outputs: external_decomposition.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
BD = Path(__file__).resolve().parent
V = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
SETS = {"Kang GSE96583": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang", "IFN-beta"),
        "GSE178429":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429", "IFN-gamma"),
        "GSE205095":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095", "TNF-alpha"),
        "GSE289019":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019", "TNF-alpha"),
        "GSE233917":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917", "IL-11")}
SEED, MIN_CTRL, MIN_HALF = 20261202, 50, 10
F = np.load(f"{V}/cxp_baseline_fits.npz", allow_pickle=True)
regs = [str(x) for x in F["regulons"]]

def split(M):
    """rows = cell types; shared = mean over cell types, specific = deviation."""
    s = M.mean(0)
    return s, M - s

rows = []
for ds, (path, cyto) in SETS.items():
    R = ad.read_h5ad(f"{path}/adata_real.h5ad"); P = ad.read_h5ad(f"{path}/adata_pred.h5ad")
    assert list(R.var_names) == regs, f"{ds}: regulon order differs"
    lab = R.obs["cytokine"].astype(str).to_numpy()
    ct = np.char.replace(np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64"), "/", "_")
    XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
    XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
    rng = np.random.default_rng(SEED)
    dg, dt, dp, names = [], [], [], []
    for t in sorted(set(ct.tolist())):
        ci = np.where((ct == t) & (lab == "control"))[0]
        ti = np.where((ct == t) & (lab == cyto))[0]
        if len(ci) < MIN_CTRL or len(ti) < 2 * MIN_HALF: continue
        perm = rng.permutation(len(ti)); gt_i, td_i = ti[perm[len(ti)//2:]], ti[perm[:len(ti)//2]]
        if min(len(gt_i), len(td_i)) < MIN_HALF: continue
        c0 = XR[ci].mean(0)
        dg.append(XR[gt_i].mean(0) - c0); dt.append(XR[td_i].mean(0) - c0)
        dp.append(XP[gt_i].mean(0) - XP[ci].mean(0)); names.append(t)
    if len(dg) < 3:
        print(f"{ds}: only {len(dg)} cell types, skipped", flush=True); continue
    G, T, Pm = np.vstack(dg), np.vstack(dt), np.vstack(dp)
    n = G.shape[0]
    for tag, M, M2 in (("observed", G, T), ("CxP model", Pm, None)):
        sh, sp_ = split(M)
        tot = float((M ** 2).sum())
        r_sh = r_sp = np.nan
        if M2 is not None:
            sh2, sp2 = split(M2)
            r_sh = float(np.corrcoef(sh, sh2)[0, 1])
            r_sp = float(np.corrcoef(sp_.ravel(), sp2.ravel())[0, 1])
        rows.append(dict(dataset=ds, cytokine=cyto, source=tag, n_cell_types=n,
                         shared_share=float(n * (sh ** 2).sum() / tot),
                         specific_share=float((sp_ ** 2).sum() / tot),
                         shared_split_half_r=r_sh, specific_split_half_r=r_sp,
                         median_pairwise_cos=float(np.median(
                             (M / np.linalg.norm(M, axis=1, keepdims=True)) @
                             (M / np.linalg.norm(M, axis=1, keepdims=True)).T
                             [np.triu_indices(n, 1)] if False else
                             ((M / np.linalg.norm(M, axis=1, keepdims=True)) @
                              (M / np.linalg.norm(M, axis=1, keepdims=True)).T)[np.triu_indices(n, 1)]))))
    print(f"{ds}: {n} cell types", flush=True)
D = pd.DataFrame(rows)
D.to_csv(BD / "external_decomposition.csv", index=False)
print(D.round(3).to_string(index=False))
