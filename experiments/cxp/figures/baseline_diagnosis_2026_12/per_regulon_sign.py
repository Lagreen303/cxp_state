#!/usr/bin/env python
"""Sign agreement resolved PER REGULON, for the model and baselines.

Pooled sign agreement hides which regulons each predictor gets right.  Here the agreement
is computed separately for each of the 666 regulons, across conditions:

  internal  across all valid (cell type x cytokine) pairs in the held-out Parse donors
  Kang      across cell types, IFN-beta versus control

Predictors: CxP model, cytokine mean, additive, cell-type mean.  (Matched training lookup
is excluded by standing decision.)  The technical duplicate is included as the ceiling:
for a given regulon it is the agreement between two independent halves of the same cells,
i.e. how reproducible that regulon's direction is at all.

Outputs: per_regulon_sign_agreement.csv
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
SEED, MIN_CTRL, MIN_HALF = 20261202, 50, 10

d = np.load(DT, allow_pickle=True); F = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
REG = np.asarray(F["regulons"]).astype(str)
fcts = [str(x) for x in F["cell_types"]]; fcys = [str(x) for x in F["cytokines"]]
nC, nK, nF = REAL.shape
VALID = np.isfinite(REAL).all(2) & np.isfinite(PRED).all(2)
d_cyto, d_ct, d_add = F["cytokine_mean"], F["celltype_mean"], F["additive"]

rows = []
# ---- internal -------------------------------------------------------------
INT = {"CxP model": PRED,
       "cytokine mean": np.broadcast_to(d_cyto[None], (nC, nK, nF)),
       "additive": np.asarray(d_add),
       "cell-type mean": np.broadcast_to(d_ct[:, None], (nC, nK, nF))}
m = VALID.ravel()
Y = REAL.reshape(nC * nK, nF)[m]
for nm, P in INT.items():
    X = np.asarray(P, dtype=np.float64).reshape(nC * nK, nF)[m]
    agree = (np.sign(X) == np.sign(Y)).mean(axis=0)
    for f_, r_ in zip(REG, agree):
        rows.append(dict(dataset="internal Parse", predictor=nm, regulon=f_,
                         sign_agree=float(r_), n_cond=int(m.sum())))
ctl = np.load(V / "controls_regulon_internal.npz", allow_pickle=True)
A = ctl["mu_gt"].astype(np.float64) - ctl["mu_ctrl_gt"].astype(np.float64)[:, None, :]
B = ctl["mu_td"].astype(np.float64) - ctl["mu_ctrl_td"].astype(np.float64)[:, None, :]
ok = np.isfinite(A).all(2) & np.isfinite(B).all(2)
ag = (np.sign(A.reshape(-1, nF)[ok.ravel()]) == np.sign(B.reshape(-1, nF)[ok.ravel()])).mean(axis=0)
for f_, r_ in zip(np.asarray(ctl["features"]).astype(str), ag):
    rows.append(dict(dataset="internal Parse", predictor="technical duplicate", regulon=f_,
                     sign_agree=float(r_), n_cond=int(ok.sum())))

# ---- Kang -----------------------------------------------------------------
R = ad.read_h5ad(f"{KANG}/adata_real.h5ad"); P = ad.read_h5ad(f"{KANG}/adata_pred.h5ad")
assert list(R.var_names) == list(REG)
lab = R.obs["cytokine"].astype(str).to_numpy()
ct = np.char.replace(np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64"), "/", "_")
XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
rng = np.random.default_rng(SEED); jc = fcys.index("IFN-beta")
obs, prd = {k: [] for k in list(INT) + ["technical duplicate"]}, []
Yk = []
for t in sorted(set(ct.tolist())):
    if t not in fcts: continue
    it = fcts.index(t)
    ci = np.where((ct == t) & (lab == "control"))[0]
    ti = np.where((ct == t) & (lab == "IFN-beta"))[0]
    if len(ci) < MIN_CTRL or len(ti) < 2 * MIN_HALF: continue
    perm = rng.permutation(len(ti)); gt_i, td_i = ti[perm[len(ti) // 2:]], ti[perm[:len(ti) // 2]]
    if min(len(gt_i), len(td_i)) < MIN_HALF: continue
    c0 = XR[ci].mean(0)
    Yk.append(XR[gt_i].mean(0) - c0)
    obs["CxP model"].append(XP[gt_i].mean(0) - XP[ci].mean(0))
    obs["cytokine mean"].append(d_cyto[jc])
    obs["additive"].append(d_add[it, jc])
    obs["cell-type mean"].append(d_ct[it])
    obs["technical duplicate"].append(XR[td_i].mean(0) - c0)
Yk = np.vstack(Yk)
print(f"Kang: {Yk.shape[0]} cell types", flush=True)
for nm, lst in obs.items():
    X = np.vstack(lst)
    agree = (np.sign(X) == np.sign(Yk)).mean(axis=0)
    for f_, r_ in zip(REG, agree):
        rows.append(dict(dataset="Kang GSE96583", predictor=nm, regulon=f_,
                         sign_agree=float(r_), n_cond=Yk.shape[0]))
D = pd.DataFrame(rows)
D.to_csv(OUT / "per_regulon_sign_agreement.csv", index=False)
print(D.groupby(["dataset", "predictor"]).sign_agree.agg(["mean", "median", "min", "max"]).round(4).to_string())
