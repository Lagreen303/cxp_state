#!/usr/bin/env python
"""Noise floor for the response decomposition.

The interaction term of an ANOVA with one observation per cell absorbs ALL residual
noise, so "64% of the observed response is interaction" is an upper bound.  Here the
held-out cells are split into two independent halves (the same fixed split used to build
the technical duplicate), each half is decomposed separately, and each component's
REPRODUCIBILITY is measured as the correlation between its two half-estimates.

reproducible energy share ~= raw share x r(half A, half B)

Outputs: decomposition_noise.csv
"""
from __future__ import annotations
import sys, numpy as np, pandas as pd
from pathlib import Path

BD = Path(__file__).resolve().parent
V = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
ctl = np.load(V / "controls_regulon_internal.npz", allow_pickle=True)
print({k: getattr(ctl[k], "shape", None) for k in ctl.files}, flush=True)

mu_gt, mu_td = ctl["mu_gt"].astype(np.float64), ctl["mu_td"].astype(np.float64)
c_gt, c_td = ctl["mu_ctrl_gt"].astype(np.float64), ctl["mu_ctrl_td"].astype(np.float64)
A = mu_gt - c_gt[:, None, :]
B = mu_td - c_td[:, None, :]
nC, nK, nF = A.shape
VALID = np.isfinite(A).all(2) & np.isfinite(B).all(2)
print(f"valid {int(VALID.sum())} of {nC*nK}", flush=True)

def decompose(T):
    T = np.where(VALID[:, :, None], T, np.nan)
    g = np.nanmean(T, axis=(0, 1))
    a = np.nanmean(T, axis=1) - g
    b = np.nanmean(T, axis=0) - g
    e = T - g[None, None] - a[:, None] - b[None]
    return dict(global_=np.broadcast_to(g, (nC, nK, nF)),
                celltype=np.broadcast_to(a[:, None], (nC, nK, nF)),
                cytokine=np.broadcast_to(b[None], (nC, nK, nF)),
                interaction=e)

DA, DB = decompose(A), decompose(B)
m = VALID[:, :, None] & np.isfinite(A) & np.isfinite(B)
tot_A = float(np.nansum(np.where(VALID[:, :, None], A, np.nan) ** 2))

rows = []
for comp in ("global_", "celltype", "cytokine", "interaction"):
    x, y = DA[comp][m], DB[comp][m]
    ok = np.isfinite(x) & np.isfinite(y)
    r = float(np.corrcoef(x[ok], y[ok])[0, 1]) if np.std(x[ok]) > 0 and np.std(y[ok]) > 0 else np.nan
    share = float(np.nansum(DA[comp][m] ** 2) / tot_A)
    rows.append(dict(component=comp.rstrip("_"), raw_share_halfA=share,
                     split_half_r=r, reproducible_share=share * max(r, 0.0)))
D = pd.DataFrame(rows)
D["reproducible_share_renorm"] = D.reproducible_share / D.reproducible_share.sum()
D.to_csv(BD / "decomposition_noise.csv", index=False)
print(D.to_string(index=False), flush=True)
print(f"\ntotal reproducible fraction of the observed response energy: "
      f"{D.reproducible_share.sum():.3f}")
