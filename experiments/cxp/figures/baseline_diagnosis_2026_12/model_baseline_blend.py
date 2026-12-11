#!/usr/bin/env python
"""If the model's departure from a baseline points the right way but is too large,
then baseline + alpha * (model - baseline) should beat both.  Test it honestly.

A single global alpha is fitted on one half of the cell types and evaluated on the
other half, both ways round, so no condition is scored with an alpha fitted on itself.

Outputs: model_baseline_blend.csv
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
de = np.load(V / "de_regulon_internal.npz", allow_pickle=True)
assert np.array_equal(de["features"].astype(str), REG)
W = M.deg_weights(de["scores_gt"])

BASE = {"cytokine mean": np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
        "additive": np.asarray(b["additive"]),
        "matched training lookup": np.asarray(b["matched_lookup"])}
folds = [(np.arange(nC) % 2 == 0), (np.arange(nC) % 2 == 1)]

def fit_alpha(B, mask):
    num = den = 0.0
    for i in np.where(mask)[0]:
        for j in range(nK):
            if not VALID[i, j]: continue
            dm = PRED[i, j] - B[i, j]; dy = REAL[i, j] - B[i, j]
            num += float(dy @ dm); den += float(dm @ dm)
    return num / den if den > 0 else 0.0

def score(P):
    acc = []
    for i in range(nC):
        for j in range(nK):
            if not VALID[i, j]: continue
            t, p, w = REAL[i, j], P[i, j], W[i, j]
            if not np.isfinite(w).all(): w = np.ones(nF)
            acc.append((M.wmse(p, t, w), M.pearson(p, t) if np.std(p) > 0 else np.nan,
                        M.sign_agreement(p, t, 1.0)))
    A = np.array(acc)
    return dict(WMSE=float(np.nanmean(A[:, 0])), Pearson=float(np.nanmean(A[:, 1])),
                SignAll=float(np.nanmean(A[:, 2])))

rows = [dict(predictor="CxP model", alpha=np.nan, **score(PRED))]
for nm, B in BASE.items():
    B = np.asarray(B, dtype=np.float64)
    rows.append(dict(predictor=nm, alpha=0.0, **score(B)))
    blend = np.empty_like(REAL); alphas = []
    for f_fit, f_eval in ((folds[0], folds[1]), (folds[1], folds[0])):
        a = fit_alpha(B, f_fit); alphas.append(a)
        blend[f_eval] = B[f_eval] + a * (PRED[f_eval] - B[f_eval])
    rows.append(dict(predictor=f"{nm} + alpha x (model - {nm})",
                     alpha=float(np.mean(alphas)), **score(blend)))
    print(f"{nm}: alphas {alphas[0]:.3f} / {alphas[1]:.3f}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(BD / "model_baseline_blend.csv", index=False)
print(R.round(4).to_string(index=False))
