#!/usr/bin/env python
"""Is CxP just reproducing the baselines?

Three questions, per (cell type, cytokine) on held-out donors:

  1. Agreement   cosine between the model's predicted delta and each baseline's delta,
                 against the cosine between the model and the OBSERVED delta.  If the
                 model sits closer to a baseline than to the truth, it is approximating
                 the baseline.
  2. Increment   does the model's DEPARTURE from a baseline point the right way?
                 pearson(observed - baseline, model - baseline).  Positive means the
                 model carries information the baseline does not.
  3. Optimal use alpha* = <y-b, m-b> / ||m-b||^2, the weight on the model's departure
                 that minimises error from baseline b.  alpha* ~ 0 means the departure is
                 worthless; alpha* ~ 1 means it is exactly right.

Outputs: model_vs_baselines.csv (per condition) and a printed summary.
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path
BD = Path(__file__).resolve().parent
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
DT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
          "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
          "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
d = np.load(DT, allow_pickle=True); b = np.load(V / "cxp_baseline_fits.npz", allow_pickle=True)
REAL, PRED = d["real_delta"].astype(np.float64), d["pred_delta"].astype(np.float64)
CT, CY = d["cell_types"].astype(str), d["cytokines"].astype(str)
nC, nK, nF = REAL.shape
VALID = np.isfinite(REAL).all(2) & np.isfinite(PRED).all(2)

BASE = {"cytokine mean": np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
        "additive": np.asarray(b["additive"]),
        "matched training lookup": np.asarray(b["matched_lookup"]),
        "cell-type mean": np.broadcast_to(b["celltype_mean"][:, None], (nC, nK, nF)),
        "global mean": np.broadcast_to(b["global_mean"][None, None], (nC, nK, nF))}

def cos(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float(u @ v / (nu * nv)) if nu > 1e-12 and nv > 1e-12 else np.nan

def pear(u, v):
    if np.std(u) < 1e-12 or np.std(v) < 1e-12: return np.nan
    return float(np.corrcoef(u, v)[0, 1])

rows = []
for i in range(nC):
    for j in range(nK):
        if not VALID[i, j]: continue
        y, m = REAL[i, j], PRED[i, j]
        rec = dict(cell_type=CT[i], cytokine=CY[j],
                   cos_model_observed=cos(m, y))
        for nm, B in BASE.items():
            bb = np.asarray(B[i, j], dtype=np.float64)
            rec[f"cos_model_{nm}"] = cos(m, bb)
            rec[f"cos_baseline_{nm}_observed"] = cos(bb, y)
            dm, dy = m - bb, y - bb
            rec[f"incr_r_{nm}"] = pear(dy, dm)
            nn = float(dm @ dm)
            rec[f"alpha_{nm}"] = float(dy @ dm / nn) if nn > 1e-12 else np.nan
        rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(BD / "model_vs_baselines.csv", index=False)

print(f"conditions: {len(D)}\n")
print(f"cosine(model, observed)                 median {D.cos_model_observed.median():.3f}")
for nm in BASE:
    print(f"\n{nm}")
    print(f"  cosine(model, baseline)               median {D[f'cos_model_{nm}'].median():.3f}")
    print(f"  cosine(baseline, observed)            median {D[f'cos_baseline_{nm}_observed'].median():.3f}")
    print(f"  incremental r(obs-base, model-base)   median {D[f'incr_r_{nm}'].median():.3f}  "
          f"mean {D[f'incr_r_{nm}'].mean():.3f}  frac>0 {(D[f'incr_r_{nm}']>0).mean():.3f}")
    print(f"  optimal weight alpha* on departure    median {D[f'alpha_{nm}'].median():.3f}  "
          f"frac>0 {(D[f'alpha_{nm}']>0).mean():.3f}")
