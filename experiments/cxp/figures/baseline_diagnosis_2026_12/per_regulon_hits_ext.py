#!/usr/bin/env python
"""Per-regulon sign HIT or MISS for CD14 Mono in the four external datasets where CxP is
NOT the best predictor.  Companion to per_regulon_hits.py (Kang, where it is).

Same protocol throughout: ground-truth and technical-duplicate halves are disjoint, the
duplicate is the ceiling, baselines are the Parse-trained fits for CD14 Mono and that
dataset's cytokine.

Outputs: per_regulon_hits_CD14Mono_external.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
OUT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12")
SETS = {"GSE178429": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429", "IFN-gamma"),
        "GSE205095": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095", "TNF-alpha"),
        "GSE289019": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019", "TNF-alpha"),
        "GSE233917": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917", "IL-11")}
CT, SEED, MIN_HALF = "CD14 Mono", 20261202, 10

F = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REG = np.asarray(F["regulons"]).astype(str)
fcts = [str(x) for x in F["cell_types"]]; fcys = [str(x) for x in F["cytokines"]]
it = fcts.index(CT)
d_cyto, d_ct, d_add = F["cytokine_mean"], F["celltype_mean"], F["additive"]

rows = []
for ds, (path, cyto) in SETS.items():
    jc = fcys.index(cyto)
    R = ad.read_h5ad(f"{path}/adata_real.h5ad"); P = ad.read_h5ad(f"{path}/adata_pred.h5ad")
    assert list(R.var_names) == list(REG), f"{ds}: regulon order differs"
    lab = R.obs["cytokine"].astype(str).to_numpy()
    ct = np.char.replace(np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64"), "/", "_")
    XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
    XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
    ci = np.where((ct == CT) & (lab == "control"))[0]
    ti = np.where((ct == CT) & (lab == cyto))[0]
    if len(ci) < 50 or len(ti) < 2 * MIN_HALF:
        print(f"{ds}: too few cells ({len(ci)} ctrl, {len(ti)} stim) -- skipped", flush=True); continue
    rng = np.random.default_rng(SEED); perm = rng.permutation(len(ti))
    gt_i, td_i = ti[perm[len(ti) // 2:]], ti[perm[:len(ti) // 2]]
    c0 = XR[ci].mean(0); obs = XR[gt_i].mean(0) - c0
    PRD = {"technical duplicate": XR[td_i].mean(0) - c0,
           "CxP model": XP[gt_i].mean(0) - XP[ci].mean(0),
           "cytokine mean": d_cyto[jc], "additive": d_add[it, jc], "cell-type mean": d_ct[it]}
    for nm, p in PRD.items():
        for f_, pv, ov in zip(REG, p, obs):
            rows.append(dict(dataset=ds, cytokine=cyto, predictor=nm, regulon=f_,
                             pred_delta=float(pv), obs_delta=float(ov),
                             correct=int(np.sign(pv) == np.sign(ov))))
    print(f"{ds} {cyto}: {len(ci)} control, {len(ti)} stim", flush=True)
D = pd.DataFrame(rows)
D.to_csv(OUT / "per_regulon_hits_CD14Mono_external.csv", index=False)
print(D.groupby(["dataset", "predictor"]).correct.mean().round(4).unstack(0).to_string())
