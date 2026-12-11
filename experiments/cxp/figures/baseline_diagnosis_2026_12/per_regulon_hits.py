#!/usr/bin/env python
"""One cell type, one cytokine: per-regulon sign HIT or MISS for every predictor.

CD14 Mono, IFN-beta, in the held-out Parse donors and in Kang GSE96583 - same cell type,
same cytokine, so the internal and external panels are directly comparable.  With a single
condition each cell is binary: did the predictor get that regulon's direction right?

Outputs: per_regulon_hits_CD14Mono.csv  (regulon, dataset, predictor, pred_delta,
         obs_delta, correct)
"""
from __future__ import annotations
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
OUT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12")
DT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
          "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
          "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
KANG = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang"
CT, CYTO = "CD14 Mono", "IFN-beta"
SEED, MIN_HALF = 20261202, 10

d = np.load(DT, allow_pickle=True); F = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
REG = np.asarray(F["regulons"]).astype(str)
fcts = [str(x) for x in F["cell_types"]]; fcys = [str(x) for x in F["cytokines"]]
it, jc = fcts.index(CT), fcys.index(CYTO)
d_cyto, d_ct, d_add = F["cytokine_mean"], F["celltype_mean"], F["additive"]

rows = []
# ---- internal: technical duplicate from the half-split controls -----------
ctl = np.load(V / "controls_regulon_internal.npz", allow_pickle=True)
cts_c = [str(x) for x in ctl["cell_types"]]; cys_c = [str(x) for x in ctl["cytokines"]]
ic, jcc = cts_c.index(CT), cys_c.index(CYTO)
# Both halves are disjoint, exactly as in the external protocol: the ground-truth half is
# the observed vector every predictor is scored against, the technical-duplicate half is the
# ceiling.  Using the FULL observed vector here would share cells with the duplicate and
# inflate the ceiling.
td_int = (ctl["mu_td"][ic, jcc].astype(np.float64) - ctl["mu_ctrl_td"][ic].astype(np.float64))
obs_int = (ctl["mu_gt"][ic, jcc].astype(np.float64) - ctl["mu_ctrl_gt"][ic].astype(np.float64))
INT = {"technical duplicate": td_int, "CxP model": PRED[it, jc], "cytokine mean": d_cyto[jc],
       "additive": d_add[it, jc], "cell-type mean": d_ct[it]}
for nm, p in INT.items():
    for f_, pv, ov in zip(REG, p, obs_int):
        rows.append(dict(dataset="internal Parse", predictor=nm, regulon=f_,
                         pred_delta=float(pv), obs_delta=float(ov),
                         correct=int(np.sign(pv) == np.sign(ov))))

# ---- Kang ------------------------------------------------------------------
R = ad.read_h5ad(f"{KANG}/adata_real.h5ad"); P = ad.read_h5ad(f"{KANG}/adata_pred.h5ad")
assert list(R.var_names) == list(REG)
lab = R.obs["cytokine"].astype(str).to_numpy()
ct = np.char.replace(np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64"), "/", "_")
XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
ci = np.where((ct == CT) & (lab == "control"))[0]
ti = np.where((ct == CT) & (lab == CYTO))[0]
rng = np.random.default_rng(SEED); perm = rng.permutation(len(ti))
gt_i, td_i = ti[perm[len(ti) // 2:]], ti[perm[:len(ti) // 2]]
c0 = XR[ci].mean(0); obs_k = XR[gt_i].mean(0) - c0
KAN = {"technical duplicate": XR[td_i].mean(0) - c0,
       "CxP model": XP[gt_i].mean(0) - XP[ci].mean(0), "cytokine mean": d_cyto[jc],
       "additive": d_add[it, jc], "cell-type mean": d_ct[it]}
print(f"Kang {CT}: {len(ci)} control, {len(ti)} {CYTO} cells", flush=True)
for nm, p in KAN.items():
    for f_, pv, ov in zip(REG, p, obs_k):
        rows.append(dict(dataset="Kang GSE96583", predictor=nm, regulon=f_,
                         pred_delta=float(pv), obs_delta=float(ov),
                         correct=int(np.sign(pv) == np.sign(ov))))
D = pd.DataFrame(rows)
D.to_csv(OUT / "per_regulon_hits_CD14Mono.csv", index=False)
print(D.groupby(["dataset", "predictor"]).correct.mean().round(4).to_string())
