#!/usr/bin/env python
"""Why do the simple baselines beat the CxP model?

Decomposes the OBSERVED cytokine response, rather than the predictions, into
    delta[c,k,:] = global + cytokine_effect[k] + celltype_effect[c] + interaction[c,k]
and asks how much of the achievable score is available from each component.

The nested ladder is NOT circular: global_mean, cytokine_mean, additive and
matched_lookup in cxp_baseline_fits.npz are all fitted on the TRAINING donors
(Donor1-6, 10-12) and scored here against the HELD-OUT donors (Donor7-9).

Outputs, into this script's directory:
    response_decomposition.csv   variance shares + shared-axis structure, per source
    component_ladder.csv         score of each nested predictor against the observed response
    decomposition_tensors.npz    observed component tensors, for the heatmap figure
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

d = np.load(DT, allow_pickle=True)
b = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
CT, CY = d["cell_types"].astype(str), d["cytokines"].astype(str)
REG = np.asarray(b["regulons"]).astype(str)
assert np.array_equal(CT, b["cell_types"].astype(str)) and np.array_equal(CY, b["cytokines"].astype(str))
nC, nK, nF = REAL.shape
print(f"tensor {REAL.shape}  cell types {nC}  cytokines {nK}  regulons {nF}", flush=True)

# ---------------------------------------------------------------- decomposition
VALID = np.isfinite(REAL).all(axis=2) & np.isfinite(PRED).all(axis=2)   # (c,k)
print(f"valid conditions {int(VALID.sum())} of {nC*nK}; dropped "
      f"{[(CT[i], CY[j]) for i, j in zip(*np.where(~VALID))]}", flush=True)

def decompose(T):
    """T[c,k,f] -> global, cell-type effect, cytokine effect, interaction.
    Unbalanced-aware: the one empty condition is excluded, not imputed."""
    T = np.where(VALID[:, :, None], T, np.nan)
    g = np.nanmean(T, axis=(0, 1))                 # (f,)
    a = np.nanmean(T, axis=1) - g                  # (c,f) cell-type effect
    bq = np.nanmean(T, axis=0) - g                 # (k,f) cytokine effect
    e = T - g[None, None] - a[:, None] - bq[None]  # interaction
    return g, a, bq, e

def shares(T):
    g, a, bq, e = decompose(T)
    nrow, ncol = VALID.sum(axis=1), VALID.sum(axis=0)
    ss = dict(global_=VALID.sum() * np.sum(g ** 2),
              celltype=float((nrow[:, None] * a ** 2).sum()),
              cytokine=float((ncol[:, None] * bq ** 2).sum()),
              interaction=float(np.nansum(e ** 2)))
    tot = float(np.nansum(np.where(VALID[:, :, None], T, np.nan) ** 2))
    out = {f"ss_{k}": v / tot for k, v in ss.items()}
    out["ss_total"] = tot
    out["ss_closure_err"] = float(abs(sum(ss.values()) - tot) / tot)
    return out

def structure(T):
    """Shared-axis energy and response diversity over the nC*nK condition vectors."""
    Fm = T.reshape(nC * nK, nF)[VALID.ravel()]
    keep = np.isfinite(Fm).all(axis=1) & (np.linalg.norm(Fm, axis=1) > 0)
    Fm = Fm[keep]
    s = np.linalg.svd(Fm, compute_uv=False)
    sc_ = np.linalg.svd(Fm - Fm.mean(0, keepdims=True), compute_uv=False)
    N = Fm / np.linalg.norm(Fm, axis=1, keepdims=True)
    Cm = N @ N.T
    iu = np.triu_indices(Cm.shape[0], 1)
    return dict(pc1_frac=float(s[0] ** 2 / (s ** 2).sum()),
                top5_frac=float((s[:5] ** 2).sum() / (s ** 2).sum()),
                pc1_frac_centred=float(sc_[0] ** 2 / (sc_ ** 2).sum()),
                median_pairwise_cos=float(np.median(Cm[iu])),
                frac_pairs_cos_gt_half=float((Cm[iu] > 0.5).mean()),
                n_cond=int(keep.sum()))

SOURCES = {
    "observed":        REAL,
    "CxP model":       PRED,
    "matched lookup":  b["matched_lookup"],
    "additive":        b["additive"],
    "cytokine mean":   np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
    "cell-type mean":  np.broadcast_to(b["celltype_mean"][:, None], (nC, nK, nF)),
}
rows = []
for name, T in SOURCES.items():
    T = np.ascontiguousarray(np.asarray(T, dtype=np.float64))
    rows.append(dict(source=name, **shares(T), **structure(T)))
    print(f"  decomposed {name}", flush=True)
DEC = pd.DataFrame(rows)
DEC.to_csv(BD / "response_decomposition.csv", index=False)
print(DEC.to_string(index=False), flush=True)

# ---------------------------------------------------------------- nested ladder
de = np.load(V / "de_regulon_internal.npz", allow_pickle=True)
assert np.array_equal(de["features"].astype(str), REG), "DE feature order differs from baseline fits"
W = M.deg_weights(de["scores_gt"])          # (c,k,f) min-max of |score|, squared

G = np.broadcast_to(b["global_mean"][None, None], (nC, nK, nF))
LADDER = {
    "0. global mean":                       G,
    "1. + cytokine main effect":            np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
    "1b. cell-type main effect only":       np.broadcast_to(b["celltype_mean"][:, None], (nC, nK, nF)),
    "2. + cell type (additive)":            b["additive"],
    "3. + interaction (matched lookup)":    b["matched_lookup"],
    "CxP model":                            PRED,
    "control (no change)":                  np.zeros_like(REAL),
}
out = []
for name, P in LADDER.items():
    P = np.ascontiguousarray(np.asarray(P, dtype=np.float64))
    per = []
    for i in range(nC):
        for j in range(nK):
            if not VALID[i, j]:
                continue
            t, p, w = REAL[i, j], P[i, j], W[i, j]
            if not np.isfinite(w).all():
                w = np.ones(nF)
            per.append(dict(cell_type=CT[i], cytokine=CY[j],
                            MSE=M.mse(p, t), WMSE=M.wmse(p, t, w),
                            Pearson=M.pearson(p, t) if np.std(p) > 0 else np.nan,
                            R2d=M.r2_on_deltas(t, p), WeightedR2d=M.r2_on_deltas(t, p, w),
                            SignAll=M.sign_agreement(p, t, 1.0),
                            SignTop10=M.sign_agreement(p, t, 0.10)))
    P_ = pd.DataFrame(per)
    P_.to_csv(BD / f"ladder_per_condition_{name.split('.')[0].replace(' ', '_')}.csv", index=False)
    out.append(dict(predictor=name, n_cond=len(P_), **P_.drop(columns=["cell_type", "cytokine"]).mean().to_dict()))
    print(f"  scored {name}", flush=True)
LAD = pd.DataFrame(out)
LAD.to_csv(BD / "component_ladder.csv", index=False)
print(LAD.to_string(index=False), flush=True)

g, a, bq, e = decompose(REAL)
np.savez_compressed(BD / "decomposition_tensors.npz", cell_types=CT, cytokines=CY, regulons=REG,
                    obs_global=g, obs_celltype=a, obs_cytokine=bq, obs_interaction=e)
print("wrote response_decomposition.csv, component_ladder.csv, decomposition_tensors.npz")
