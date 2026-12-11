#!/usr/bin/env python
"""Do the baselines still beat CxP once uninformative features are excluded?

Recomputes the nested ladder restricted, per condition, to the features that are
differentially active in that condition.  All predictors are scored on the SAME selected
feature set, so the comparison between predictors is fair; absolute values are optimistic
because the selection uses data that includes the evaluation donors.

Outputs: metrics_on_de_features.csv
"""
from __future__ import annotations
import sys, numpy as np, pandas as pd
from pathlib import Path
BD = Path(__file__).resolve().parent
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
DT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
          "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
          "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
sys.path.insert(0, str(V))
from cellsimbench_cxp import metrics as M

d = np.load(DT, allow_pickle=True); b = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
CT, CY = d["cell_types"].astype(str), d["cytokines"].astype(str)
REG = np.asarray(b["regulons"]).astype(str)
nC, nK, nF = REAL.shape
VALID = np.isfinite(REAL).all(2) & np.isfinite(PRED).all(2)

dar = np.load(BD / "dar_regulon.npz", allow_pickle=True)
dct = [str(x) for x in dar["cell_types"]]; dcy = [str(x) for x in dar["cytokines"]]
dfe = np.asarray(dar["features"]).astype(str)
fi = pd.Index(dfe).get_indexer(REG); assert (fi >= 0).all()
ci = [dct.index(t) for t in CT]; ki = [dcy.index(k) for k in CY]
QC = dar["q_percell"][np.ix_(ci, ki)][:, :, fi]
QD = dar["q_donor"][np.ix_(ci, ki)][:, :, fi]

G = np.broadcast_to(b["global_mean"][None, None], (nC, nK, nF))
LADDER = {"global mean": G,
          "+ cytokine main effect": np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
          "+ cell type (additive)": b["additive"],
          "+ interaction (matched lookup)": b["matched_lookup"],
          "CxP model": PRED}
SEL = {"all features": None, "differentially active, per-cell": QC, "differentially active, donor": QD}

rows = []
for selname, Q in SEL.items():
    for name, P in LADDER.items():
        P = np.ascontiguousarray(np.asarray(P, dtype=np.float64)); acc = []
        for i in range(nC):
            for j in range(nK):
                if not VALID[i, j]: continue
                m = np.ones(nF, bool) if Q is None else (Q[i, j] < 0.05)
                if m.sum() < 10: continue
                t, p = REAL[i, j][m], P[i, j][m]
                acc.append((M.mse(p, t), M.pearson(p, t) if np.std(p) > 0 else np.nan,
                            M.sign_agreement(p, t, 1.0), int(m.sum())))
        A = np.array(acc, dtype=float)
        rows.append(dict(selection=selname, predictor=name, n_cond=len(A),
                         median_n_feat=float(np.median(A[:, 3])),
                         MSE=float(np.nanmean(A[:, 0])), Pearson=float(np.nanmean(A[:, 1])),
                         SignAll=float(np.nanmean(A[:, 2]))))
        print(f"  {selname:34s} {name:32s} n={len(A):5d}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(BD / "metrics_on_de_features.csv", index=False)
print(R.pivot_table(index="predictor", columns="selection",
                    values=["Pearson", "SignAll"]).round(3).to_string())
