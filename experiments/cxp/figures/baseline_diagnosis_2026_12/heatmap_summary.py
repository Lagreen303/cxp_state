#!/usr/bin/env python
"""Quantitative companion to the response heatmaps.

The heatmap figure itself is large; this exports the small table that carries the same
comparison: for each source and each cell type, how well its 666-regulon response matrix
matches the observed one, how large its responses are, and how many regulons it actually
moves.  Writes heatmap_summary.csv.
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

SRC = {"observed": REAL, "matched training lookup": b["matched_lookup"], "CxP model": PRED,
       "additive": b["additive"],
       "cytokine mean": np.broadcast_to(b["cytokine_mean"][None], (nC, nK, nF)),
       "cell-type mean": np.broadcast_to(b["celltype_mean"][:, None], (nC, nK, nF))}
obs_rms = np.sqrt(np.nanmean(np.where(VALID[:, :, None], REAL, np.nan) ** 2))

rows = []
for name, T in SRC.items():
    T = np.asarray(T, dtype=np.float64)
    for i in range(nC):
        m = VALID[i]
        if m.sum() == 0: continue
        x, y = REAL[i, m].ravel(), T[i, m].ravel()
        ok = np.isfinite(x) & np.isfinite(y)
        r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if np.std(y[ok]) > 0 else np.nan
        rms = float(np.sqrt(np.mean(y[ok] ** 2)))
        # how many regulons does this source actually move in this cell type?
        amp = np.abs(T[i, m]).mean(axis=0)
        rows.append(dict(source=name, cell_type=CT[i], pearson_vs_observed=r,
                         rms=rms, rms_ratio=rms / obs_rms,
                         sign_agree=float((np.sign(y[ok]) == np.sign(x[ok])).mean()),
                         n_regulons_above_10pct=int((amp > 0.10 * amp.max()).sum()),
                         gini=float(np.sum((2 * np.arange(1, nF + 1) - nF - 1) * np.sort(amp))
                                    / (nF * np.sum(amp)))))
S = pd.DataFrame(rows)
S.to_csv(BD / "heatmap_summary.csv", index=False)
print(S.groupby("source")[["pearson_vs_observed", "rms_ratio", "sign_agree",
                           "n_regulons_above_10pct", "gini"]].mean().round(4).to_string())
