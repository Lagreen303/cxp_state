#!/usr/bin/env python
"""Two pieces of work that do not depend on the running Tier 1 jobs.

A. SCOPE AUDIT. Which cytokines have a detectable response in the Parse data at all?
   If a cytokine's training signal is near-absent, no architecture can predict it and the
   paper should scope its claim rather than retrain.  Uses the vs-control DAR layer.

B. LOW-RANK INTERACTION MODEL -- the minimal reference every deep model should have to beat.
   The training-donor response decomposes into global + cytokine + cell type + interaction.
   The matched training lookup uses the interaction in full, which also fits training noise.
   Here the interaction is truncated to rank r (SVD of the (18*90) x 666 interaction matrix)
   and the prediction global + cytokine + cell type + rank-r interaction is scored on the
   HELD-OUT donors.  r = 0 is the additive baseline; r = full is the matched lookup.
   If an intermediate r wins, the lookup is overfitting and a better baseline exists.

Outputs: scope_audit.csv, lowrank_interaction.csv
"""
from __future__ import annotations
import sys, numpy as np, pandas as pd
from pathlib import Path
CXP = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state")
V = CXP / "experiments/cxp/figures/validation_2026_11"
BD = CXP / "experiments/cxp/figures/baseline_diagnosis_2026_12"
DT = (CXP / "experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/"
      "eval_best.ckpt/pathway_delta_metrics/sign_concordance/delta_tensors.npz")
sys.path.insert(0, str(V))
from cellsimbench_cxp import metrics as M

# ---------------- A: scope audit -------------------------------------------
dar = np.load(BD / "dar_regulon.npz", allow_pickle=True)
cts = np.asarray(dar["cell_types"]).astype(str); cys = np.asarray(dar["cytokines"]).astype(str)
qd, qc, dl = dar["q_donor"], dar["q_percell"], dar["delta"]
ok = np.isfinite(dl).all(2)
rows = []
for j, k in enumerate(cys):
    m = ok[:, j]
    if m.sum() == 0: continue
    nd = (qd[:, j][m] < 0.05).sum(1); nc = (qc[:, j][m] < 0.05).sum(1)
    rows.append(dict(cytokine=k, n_celltypes=int(m.sum()),
                     median_sig_donor=float(np.median(nd)), mean_sig_donor=float(nd.mean()),
                     median_sig_percell=float(np.median(nc)), mean_sig_percell=float(nc.mean()),
                     frac_ct_with_any_donor_sig=float((nd > 0).mean()),
                     rms_delta=float(np.sqrt((dl[:, j][m] ** 2).mean()))))
S = pd.DataFrame(rows).sort_values("mean_sig_donor", ascending=False)
S.to_csv(BD / "scope_audit.csv", index=False)
print("=== SCOPE AUDIT: cytokines with the MOST detectable response (donor-level) ===")
print(S.head(12)[["cytokine", "median_sig_donor", "mean_sig_donor", "frac_ct_with_any_donor_sig", "rms_delta"]].round(3).to_string(index=False))
print("\n=== cytokines with the LEAST ===")
print(S.tail(12)[["cytokine", "median_sig_donor", "mean_sig_donor", "frac_ct_with_any_donor_sig", "rms_delta"]].round(3).to_string(index=False))
for probe in ("TNF-alpha", "IL-11", "IFN-beta", "IFN-gamma", "IFN-alpha2", "IL-4", "IL-2"):
    r_ = S[S.cytokine == probe]
    if len(r_):
        print(f"  {probe:12s} rank {int(S.index.get_indexer(r_.index)[0]) + 1:3d}/{len(S)}  "
              f"mean_sig_donor {float(r_.mean_sig_donor.iloc[0]):7.2f}  rms {float(r_.rms_delta.iloc[0]):.4f}")

# ---------------- B: low-rank interaction ----------------------------------
d = np.load(DT, allow_pickle=True); F = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
REG = np.asarray(F["regulons"]).astype(str)
nC, nK, nF = REAL.shape
VALID = np.isfinite(REAL).all(2) & np.isfinite(PRED).all(2)
de = np.load(V / "de_regulon_internal.npz", allow_pickle=True)
assert np.array_equal(de["features"].astype(str), REG)
W = M.deg_weights(de["scores_gt"])
TR = np.asarray(F["matched_lookup"], dtype=np.float64)        # training-donor response tensor

g = TR.mean(axis=(0, 1)); a = TR.mean(axis=1) - g; b = TR.mean(axis=0) - g
E = TR - g[None, None] - a[:, None] - b[None]                 # training interaction
Em = E.reshape(nC * nK, nF)
U, s, Vt = np.linalg.svd(Em, full_matrices=False)
print(f"\ninteraction spectrum: top-5 energy {np.cumsum(s**2)[:5] / (s**2).sum()}")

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

base = g[None, None] + a[:, None] + b[None]
out = [dict(rank=-1, predictor="CxP model", **score(PRED))]
for r in [0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, min(nC * nK, nF)]:
    Ek = (U[:, :r] * s[:r]) @ Vt[:r] if r > 0 else np.zeros_like(Em)
    P = base + Ek.reshape(nC, nK, nF)
    nm = ("additive (rank 0)" if r == 0 else
          "matched lookup (full rank)" if r >= min(nC * nK, nF) else f"low-rank interaction r={r}")
    out.append(dict(rank=r, predictor=nm, **score(P)))
    print(f"  r={r:4d}  {nm:30s} WMSE {out[-1]['WMSE']:.4f}  Pearson {out[-1]['Pearson']:.4f}  sign {out[-1]['SignAll']:.4f}", flush=True)
R = pd.DataFrame(out)
R.to_csv(BD / "lowrank_interaction.csv", index=False)
best = R[R["rank"] >= 0].sort_values("WMSE").iloc[0]
print(f"\nBEST: {best.predictor}  WMSE {best.WMSE:.4f}  vs matched lookup "
      f"{float(R[R['rank'] >= min(nC*nK, nF)].WMSE.iloc[0]):.4f}  vs CxP {float(R[R['rank'] == -1].WMSE.iloc[0]):.4f}")
