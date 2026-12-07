#!/usr/bin/env python3
"""Cytokine retrieval from the cached pseudobulk delta tensors.

For each cell type, correlate every predicted perturbation delta against every
observed one and ask where the matching cytokine ranks. Chance is 1/n_cytokines.
Feature-space agnostic, so the same script scores the gene arm and the pathway
arm and the two are directly comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def retrieval(npz_path: Path) -> tuple[pd.DataFrame, dict]:
    z = np.load(npz_path, allow_pickle=True)
    DR = z["real_delta"].astype(np.float64)
    DP = z["pred_delta"].astype(np.float64)
    cts = [str(x) for x in z["cell_types"]]
    nC, nK, _ = DR.shape
    rows = []
    for i, ct in enumerate(cts):
        valid = [j for j in range(nK)
                 if np.isfinite(DR[i, j]).all() and np.isfinite(DP[i, j]).all()]
        if len(valid) < 2:
            continue
        A, B = DP[i, valid], DR[i, valid]
        A = (A - A.mean(1, keepdims=True)) / A.std(1, keepdims=True)
        B = (B - B.mean(1, keepdims=True)) / B.std(1, keepdims=True)
        C = A @ B.T / A.shape[1]          # Pearson, predicted k vs observed l
        # Retrieval is asymmetric and both conventions appear in the literature,
        # so report both rather than let a silent choice decide the headline:
        #   pred-query  given a PREDICTED profile, rank the observed cytokines
        #   real-query  given an OBSERVED profile, rank the predicted cytokines
        rk_pred = np.array([int(np.where(np.argsort(-C[k]) == k)[0][0]) + 1
                            for k in range(len(valid))])
        rk_real = np.array([int(np.where(np.argsort(-C[:, l]) == l)[0][0]) + 1
                            for l in range(len(valid))])
        row = dict(cell_type=ct, n_cytokines=len(valid), chance_top1=1.0 / len(valid))
        for lab, rk in (("predquery", rk_pred), ("realquery", rk_real)):
            row[f"top1_{lab}"] = float((rk == 1).mean())
            row[f"top5_{lab}"] = float((rk <= 5).mean())
            row[f"top10_{lab}"] = float((rk <= 10).mean())
            row[f"median_rank_{lab}"] = float(np.median(rk))
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("top1_predquery", ascending=False)
    summ = {"n_cell_types": int(len(df)),
            "chance_top1": float(df.chance_top1.mean()),
            "tensors": str(npz_path)}
    for lab in ("predquery", "realquery"):
        summ[f"top1_mean_{lab}"] = float(df[f"top1_{lab}"].mean())
        summ[f"top5_mean_{lab}"] = float(df[f"top5_{lab}"].mean())
        summ[f"top10_mean_{lab}"] = float(df[f"top10_{lab}"].mean())
        summ[f"median_rank_median_{lab}"] = float(df[f"median_rank_{lab}"].median())
    return df, summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    df, summ = retrieval(Path(args.tensors))
    df.to_csv(out / f"{args.prefix}cytokine_retrieval_per_celltype.csv", index=False)
    (out / f"{args.prefix}cytokine_retrieval_summary.json").write_text(
        json.dumps(summ, indent=2) + "\n")
    print(df.round(4).to_string(index=False))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
