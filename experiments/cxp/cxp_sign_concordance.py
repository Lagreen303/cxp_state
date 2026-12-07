#!/usr/bin/env python3
"""Direction-of-effect concordance between observed and predicted pathway shifts.

Question: pathways that increase from real control to real perturbed -- are they
also increased in the prediction?

Computes, per (cell_type, cytokine):
  real_delta = mean(real pathway scores | cytokine) - mean(real | control)
  pred_delta = mean(pred pathway scores | cytokine) - mean(pred | control)
then sign agreement overall and stratified by |real_delta| rank, split by the
direction of the TRUE move, plus a 2x2 contingency and an empirical null from
permuting cytokine labels within each cell type.

Caches both delta tensors to delta_tensors.npz so follow-up analyses need no re-decode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact, pearsonr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pathway-dir", required=True, help="dir holding adata_{pred,real}_pathway.h5ad")
    ap.add_argument("--pred-h5ad", default=None,
                    help="override the predicted h5ad filename inside --pathway-dir "
                         "(e.g. adata_pred.h5ad for the gene-space arm)")
    ap.add_argument("--real-h5ad", default=None,
                    help="override the observed h5ad filename inside --pathway-dir")
    ap.add_argument("--var-names-pkl", default=None,
                    help="var_dims.pkl whose 'gene_names' replace the h5ad var_names. "
                         "tx predict builds adata_{pred,real} without a var, so their "
                         "var_names are '0'..'N-1'; without this the cached feature "
                         "labels in delta_tensors.npz are positional, not symbols.")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pert-col", default="cytokine")
    ap.add_argument("--celltype-col", default="cell_type")
    ap.add_argument("--control", default="PBS")
    ap.add_argument("--n-perm", type=int, default=200)
    args = ap.parse_args()

    pdir = Path(args.pathway_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("[1/5] loading feature-space h5ads", flush=True)
    ap_ = ad.read_h5ad(pdir / (args.pred_h5ad or "adata_pred_pathway.h5ad"))
    ar_ = ad.read_h5ad(pdir / (args.real_h5ad or "adata_real_pathway.h5ad"))
    # float32 is kept so a 1.9M x 2,000 gene matrix fits; every pseudobulk mean
    # below accumulates in float64, which is what the float64 cast bought before.
    P = np.asarray(ap_.X, dtype=np.float32)
    R = np.asarray(ar_.X, dtype=np.float32)
    obs = ap_.obs
    pathways = np.asarray(ar_.var_names.astype(str))
    if args.var_names_pkl:
        import pickle as _pickle
        with open(args.var_names_pkl, "rb") as fh:
            _gn = [str(g) for g in _pickle.load(fh)["gene_names"]]
        if len(_gn) == R.shape[1]:
            pathways = np.asarray(_gn)
            print(f"      feature names taken from {args.var_names_pkl}", flush=True)
        else:
            raise SystemExit(f"var_dims gene_names n={len(_gn)} != n_features={R.shape[1]}")
    del ap_, ar_
    print(f"      P{P.shape} R{R.shape}", flush=True)

    cts = obs[args.celltype_col].astype(str).to_numpy()
    prt = obs[args.pert_col].astype(str).to_numpy()
    cell_types = sorted(pd.unique(cts))
    cytokines = sorted([p for p in pd.unique(prt) if p != args.control])

    print("[2/5] building pseudobulk delta tensors", flush=True)
    nC, nK, nP = len(cell_types), len(cytokines), P.shape[1]
    DR = np.full((nC, nK, nP), np.nan)
    DP = np.full((nC, nK, nP), np.nan)
    n_cells = np.zeros((nC, nK), dtype=np.int64)
    n_ctrl = np.zeros(nC, dtype=np.int64)
    for i, ct in enumerate(cell_types):
        m_ct = cts == ct
        prt_ct = prt[m_ct]
        P_ct, R_ct = P[m_ct], R[m_ct]
        m_c = prt_ct == args.control
        n_ctrl[i] = int(m_c.sum())
        if n_ctrl[i] == 0:
            continue
        pc, rc = P_ct[m_c].mean(axis=0, dtype=np.float64), R_ct[m_c].mean(axis=0, dtype=np.float64)
        for j, k in enumerate(cytokines):
            m_k = prt_ct == k
            if not m_k.any():
                continue
            n_cells[i, j] = int(m_k.sum())
            DP[i, j] = P_ct[m_k].mean(axis=0, dtype=np.float64) - pc
            DR[i, j] = R_ct[m_k].mean(axis=0, dtype=np.float64) - rc
        print(f"      {ct}: ctrl={n_ctrl[i]}", flush=True)
    del P, R

    np.savez_compressed(
        outdir / "delta_tensors.npz",
        real_delta=DR.astype(np.float32),
        pred_delta=DP.astype(np.float32),
        cell_types=np.array(cell_types),
        cytokines=np.array(cytokines),
        pathways=pathways,
        n_cells=n_cells,
        n_ctrl=n_ctrl,
    )
    print(f"      cached delta_tensors.npz  {DR.shape}", flush=True)

    print("[3/5] sign concordance", flush=True)
    fracs = [0.01, 0.05, 0.10, 0.25, 0.50, 1.00]
    rows = []
    for i, ct in enumerate(cell_types):
        for j, k in enumerate(cytokines):
            dr, dp = DR[i, j], DP[i, j]
            if not np.isfinite(dr).all():
                continue
            order = np.argsort(-np.abs(dr))
            rec = {
                "cell_type": ct,
                args.pert_col: k,
                "n_cells_pert": int(n_cells[i, j]),
                "n_cells_ctrl": int(n_ctrl[i]),
                "pearson_delta": float(pearsonr(dp, dr)[0]),
            }
            # 2x2 on all pathways
            ru, pu = dr > 0, dp > 0
            a = int((ru & pu).sum())          # real up, pred up
            b = int((ru & ~pu).sum())         # real up, pred down
            cc = int((~ru & pu).sum())        # real down, pred up
            d = int((~ru & ~pu).sum())        # real down, pred down
            rec.update(n_real_up=a + b, n_real_down=cc + d,
                       up_recall=a / (a + b) if (a + b) else np.nan,
                       down_recall=d / (cc + d) if (cc + d) else np.nan)
            orr, pf = fisher_exact([[a, b], [cc, d]])
            rec["odds_ratio"] = float(orr)
            rec["fisher_p"] = float(pf)
            for f in fracs:
                kk = max(4, int(round(f * len(dr))))
                sel = order[:kk]
                agree = int((np.sign(dr[sel]) == np.sign(dp[sel])).sum())
                rec[f"sign_agree_top{int(f*100)}pct"] = agree / kk
                if f == 1.00:
                    rec["binom_p_all"] = float(binomtest(agree, kk, 0.5).pvalue)
                    rec["n_pathways"] = kk
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "sign_concordance_per_pert.csv", index=False)

    agg_cols = [c for c in df.columns if c.startswith("sign_agree_")] + [
        "up_recall", "down_recall", "odds_ratio", "pearson_delta"
    ]
    agg = df.groupby("cell_type")[agg_cols].mean().reset_index()
    agg["n_cells_ctrl"] = [int(n_ctrl[cell_types.index(c)]) for c in agg.cell_type]
    agg = agg.sort_values("sign_agree_top10pct", ascending=False)
    agg.to_csv(outdir / "sign_concordance_per_celltype.csv", index=False)

    print("[4/5] empirical null by permuting cytokine labels within cell type", flush=True)
    rng = np.random.default_rng(0)
    null_sign, null_pear = [], []
    for _ in range(args.n_perm):
        for i, ct in enumerate(cell_types):
            valid = [j for j in range(nK) if np.isfinite(DR[i, j]).all()]
            if len(valid) < 2:
                continue
            perm = rng.permutation(valid)
            for j, jp in zip(valid, perm):
                if j == jp:
                    continue
                dr, dp = DR[i, j], DP[i, jp]
                order = np.argsort(-np.abs(dr))[: max(4, int(0.10 * nP))]
                null_sign.append(float((np.sign(dr[order]) == np.sign(dp[order])).mean()))
                null_pear.append(float(pearsonr(dp, dr)[0]))
    null_sign = np.asarray(null_sign)
    null_pear = np.asarray(null_pear)
    np.savez_compressed(outdir / "permutation_null.npz", sign_top10=null_sign, pearson=null_pear)

    print("[5/5] summary", flush=True)
    # The null permutes perturbation labels within a cell type, so it is only
    # defined when a cell type carries >=2 scorable perturbations.  Single-
    # perturbation external datasets (Kang stim, GSE178429 IFN-gamma) yield no
    # draws; report the null as absent rather than crashing on np.quantile.
    have_null = null_sign.size > 0
    summary = {
        "kind": "cxp_sign_concordance",
        "n_pairs": int(df.shape[0]),
        "n_pathways": int(nP),
        "observed": {
            f"sign_agree_top{int(f*100)}pct_mean": float(df[f"sign_agree_top{int(f*100)}pct"].mean())
            for f in fracs
        },
        "up_recall_mean": float(df["up_recall"].mean()),
        "down_recall_mean": float(df["down_recall"].mean()),
        "odds_ratio_median": float(df["odds_ratio"].median()),
        "frac_pairs_fisher_p_lt_0.05": float((df["fisher_p"] < 0.05).mean()),
        "pearson_delta_mean": float(df["pearson_delta"].mean()),
        "null": ({
            "n_draws": int(null_sign.size),
            "sign_top10_mean": float(null_sign.mean()),
            "sign_top10_sd": float(null_sign.std()),
            "sign_top10_p95": float(np.quantile(null_sign, 0.95)),
            "sign_top10_p99": float(np.quantile(null_sign, 0.99)),
            "pearson_mean": float(null_pear.mean()),
            "pearson_sd": float(null_pear.std()),
            "pearson_p95": float(np.quantile(null_pear, 0.95)),
            "pearson_p99": float(np.quantile(null_pear, 0.99)),
        } if have_null else {
            "n_draws": 0,
            "note": "label-permutation null undefined: no cell type has >=2 scorable perturbations",
        }),
    }
    obs_top10 = float(df["sign_agree_top10pct"].mean())
    if have_null:
        summary["sign_top10_z_vs_null"] = (obs_top10 - null_sign.mean()) / null_sign.std()
        summary["pearson_z_vs_null"] = (
            float(df["pearson_delta"].mean()) - null_pear.mean()
        ) / null_pear.std()
    else:
        summary["sign_top10_z_vs_null"] = None
        summary["pearson_z_vs_null"] = None
    (outdir / "sign_concordance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(agg.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
