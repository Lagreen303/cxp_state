#!/usr/bin/env python
"""Do the model and the baselines call the SAME regulons up and down?

The sign-agreement-with-observed heatmap answers "who is right".  This answers a different
question: how much of the model's predicted direction is shared with each baseline.  For
every external dataset x cell type it computes the fraction of the 666 regulons on which
two PREDICTORS agree in sign (not whether either is correct).

Deltas, all control-anchored exactly as in run_external_calibration.py:
    CxP model          XP[stim].mean - XP[control].mean
    cytokine mean      d_cyto[cytokine]
    additive           d_add[cell type, cytokine]
    matched lookup     d_match[cell type, cytokine]
    cell-type mean     d_ct[cell type]
    observed           XR[gt half].mean - XR[control].mean

Outputs: external_predictor_sign_concordance.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
OUT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12")
SETS = {"Kang GSE96583": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang", "IFN-beta"),
        "GSE178429":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429", "IFN-gamma"),
        "GSE205095":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095", "TNF-alpha"),
        "GSE289019":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019", "TNF-alpha"),
        "GSE233917":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917", "IL-11")}
SEED, MIN_CTRL, MIN_HALF = 20261202, 50, 10
F = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
regs = [str(x) for x in F["regulons"]]; fcts = [str(x) for x in F["cell_types"]]
fcys = [str(x) for x in F["cytokines"]]
d_match, d_cyto, d_ct, d_add = F["matched_lookup"], F["cytokine_mean"], F["celltype_mean"], F["additive"]

rows = []
for ds, (path, cyto) in SETS.items():
    R = ad.read_h5ad(f"{path}/adata_real.h5ad"); P = ad.read_h5ad(f"{path}/adata_pred.h5ad")
    assert list(R.var_names) == regs, f"{ds}: regulon order differs"
    lab = R.obs["cytokine"].astype(str).to_numpy()
    ct = np.char.replace(np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64"), "/", "_")
    XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
    XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
    rng = np.random.default_rng(SEED); jc = fcys.index(cyto)
    for t in sorted(set(ct.tolist())):
        if t not in fcts: continue
        it = fcts.index(t)
        ci = np.where((ct == t) & (lab == "control"))[0]
        ti = np.where((ct == t) & (lab == cyto))[0]
        if len(ci) < MIN_CTRL or len(ti) < 2 * MIN_HALF: continue
        perm = rng.permutation(len(ti)); gt_i = ti[perm[len(ti) // 2:]]
        if min(len(gt_i), len(ti) - len(gt_i)) < MIN_HALF: continue
        DEL = {"observed": XR[gt_i].mean(0) - XR[ci].mean(0),
               "CxP model": XP[gt_i].mean(0) - XP[ci].mean(0),
               "cytokine mean": d_cyto[jc], "additive": d_add[it, jc],
               "matched training lookup": d_match[it, jc], "cell-type mean": d_ct[it]}
        names = list(DEL)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = DEL[names[i]], DEL[names[j]]
                rows.append(dict(dataset=ds, cytokine=cyto, cell_type=t, a=names[i], b=names[j],
                                 n_feat=len(a), concordance=float((np.sign(a) == np.sign(b)).mean()),
                                 cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))))
        # direction split: of the regulons the model moves UP, what fraction does each baseline move up?
        up = DEL["CxP model"] > 0
        for nm in ("cytokine mean", "additive", "matched training lookup", "observed"):
            rows.append(dict(dataset=ds, cytokine=cyto, cell_type=t, a="CxP model up-set", b=nm,
                             n_feat=int(up.sum()),
                             concordance=float((DEL[nm][up] > 0).mean()), cosine=np.nan))
    print(f"{ds}: done", flush=True)
D = pd.DataFrame(rows)
D.to_csv(OUT / "external_predictor_sign_concordance.csv", index=False)
pair = D[D.a != "CxP model up-set"]
print(pair[pair.a == "CxP model"].groupby("b")[["concordance", "cosine"]].mean().round(4).to_string())
print()
print(pair[(pair.a == "observed")].groupby("b")[["concordance"]].mean().round(4).to_string())
