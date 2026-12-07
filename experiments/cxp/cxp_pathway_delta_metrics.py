#!/usr/bin/env python3
"""Signed-safe pathway-space metrics for the CxP no-ReLU arm.

cell-eval 0.8.x refuses any matrix with a negative value (`guess_is_lognorm`
raises unconditionally on min < 0), so it cannot score signed pathway-activity
scores. The old pipeline only passed that gate because adata.X had been clipped
to [0, 14], which rectified both prediction and ground truth.

This script reproduces cell-eval's own metric definitions on signed data:
  pseudobulk            = per-perturbation MEAN over cells      (cell_eval._types._anndata._bulk_anndata)
  perturbation_effect   = pert_pseudobulk - ctrl_pseudobulk, each side using ITS OWN control
  pearson_delta         = pearsonr(pred_effect, real_effect)[0] across pathway dims
  mse_delta / mae_delta = same deltas through sklearn mean_squared_error / mean_absolute_error
  mse / mae             = on absolute pseudobulk (no delta)
and adds spearman_delta and cosine_delta, which are also well defined for signed input.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

REPO = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state")
sys.path.insert(0, str(REPO / "experiments" / "cxp"))

from cxp_collectri_posthoc import (  # noqa: E402
    build_pathway_anndata_pair,
    load_posthoc_config,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--checkpoint-step", type=int, required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--write-pathway-h5ads", action="store_true")
    args = ap.parse_args()

    cfg = load_posthoc_config(args.config)
    eval_dir = Path(args.eval_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pert_col = str(cfg["pert_col"])
    ct_col = str(cfg["cell_type_key"])
    control = str(cfg["control_pert"])

    space = str(cfg.get("space", "pathway")).lower()
    if space == "gene":
        # Gene-space arm (X_state + gene decoder): adata_{pred,real}.X already hold
        # the decoder's gene output, so there is nothing to decode. Keep float32 and
        # accumulate the pseudobulk means in float64 instead of materialising a
        # float64 copy of a 1.9M x 2,000 matrix.
        import anndata as _ad
        import pickle as _pickle

        print("[1/4] loading gene-space h5ads (no decode)", flush=True)
        adata_pred = _ad.read_h5ad(eval_dir / "adata_pred.h5ad")
        adata_real = _ad.read_h5ad(eval_dir / "adata_real.h5ad")
        P = np.asarray(adata_pred.X, dtype=np.float32)
        R = np.asarray(adata_real.X, dtype=np.float32)
        obs = adata_pred.obs
        names = np.asarray(adata_real.var_names.astype(str))
        vd_path = cfg.get("var_dims_pkl")
        if vd_path:
            with open(vd_path, "rb") as fh:
                gene_names = [str(g) for g in _pickle.load(fh)["gene_names"]]
            if len(gene_names) == R.shape[1]:
                names = np.asarray(gene_names)
            else:
                print(f"      WARNING: var_dims gene_names n={len(gene_names)} != "
                      f"n_features={R.shape[1]}; keeping h5ad var_names", flush=True)
        pathways = names
        meta = {"space": "gene", "n_features": int(R.shape[1]),
                "n_cells": int(R.shape[0]), "decoded": False,
                "gene_names_from": str(vd_path) if vd_path else "h5ad var_names"}
        print(f"      {meta}", flush=True)
    else:
        print("[1/4] decoding latents to pathway space", flush=True)
        adata_pred, adata_real, meta = build_pathway_anndata_pair(
            cfg, eval_dir, checkpoint_step=args.checkpoint_step
        )
        print(f"      {meta}", flush=True)

        P = np.asarray(adata_pred.X, dtype=np.float64)
        R = np.asarray(adata_real.X, dtype=np.float64)
        obs = adata_pred.obs
        pathways = np.asarray(adata_real.var_names.astype(str))

    print(
        f"      pred: min={P.min():.4f} max={P.max():.4f} frac_neg={(P < 0).mean():.4f}\n"
        f"      real: min={R.min():.4f} max={R.max():.4f} frac_neg={(R < 0).mean():.4f}",
        flush=True,
    )

    if args.write_pathway_h5ads:
        print("[2/4] writing pathway-space h5ads", flush=True)
        adata_pred.write_h5ad(outdir / "adata_pred_pathway.h5ad")
        adata_real.write_h5ad(outdir / "adata_real_pathway.h5ad")
    else:
        print("[2/4] skipping pathway-space h5ads", flush=True)

    del adata_pred, adata_real

    print("[3/4] per cell type x perturbation delta metrics", flush=True)
    ct_vals = obs[ct_col].astype(str).to_numpy()
    pert_vals = obs[pert_col].astype(str).to_numpy()

    rows = []
    per_pathway_rows = []
    for ct in sorted(pd.unique(ct_vals)):
        ct_mask = ct_vals == ct
        ct_perts = pert_vals[ct_mask]
        ctrl_mask_local = ct_perts == control
        n_ctrl = int(ctrl_mask_local.sum())
        if n_ctrl == 0:
            print(f"      skip {ct}: no {control} cells", flush=True)
            continue
        P_ct = P[ct_mask]
        R_ct = R[ct_mask]
        pred_ctrl_bulk = P_ct[ctrl_mask_local].mean(axis=0, dtype=np.float64)
        real_ctrl_bulk = R_ct[ctrl_mask_local].mean(axis=0, dtype=np.float64)

        ct_pred_deltas = []
        ct_real_deltas = []
        for pert in sorted(pd.unique(ct_perts)):
            if pert == control:
                continue
            m = ct_perts == pert
            n_pert = int(m.sum())
            pred_bulk = P_ct[m].mean(axis=0, dtype=np.float64)
            real_bulk = R_ct[m].mean(axis=0, dtype=np.float64)
            dp = pred_bulk - pred_ctrl_bulk
            dr = real_bulk - real_ctrl_bulk
            ct_pred_deltas.append(dp)
            ct_real_deltas.append(dr)

            denom = np.linalg.norm(dp) * np.linalg.norm(dr)
            rows.append(
                {
                    "cell_type": ct,
                    pert_col: pert,
                    "n_cells_pert": n_pert,
                    "n_cells_ctrl": n_ctrl,
                    "pearson_delta": float(pearsonr(dp, dr)[0]),
                    "spearman_delta": float(spearmanr(dp, dr)[0]),
                    "cosine_delta": float(np.dot(dp, dr) / denom) if denom > 0 else np.nan,
                    "mse_delta": float(np.mean((dp - dr) ** 2)),
                    "mae_delta": float(np.mean(np.abs(dp - dr))),
                    "mse": float(np.mean((pred_bulk - real_bulk) ** 2)),
                    "mae": float(np.mean(np.abs(pred_bulk - real_bulk))),
                    "real_delta_l2": float(np.linalg.norm(dr)),
                    "pred_delta_l2": float(np.linalg.norm(dp)),
                }
            )

        # per-pathway correlation across perturbations, within this cell type
        DP = np.vstack(ct_pred_deltas)
        DR = np.vstack(ct_real_deltas)
        for j, pw in enumerate(pathways):
            sd_p, sd_r = DP[:, j].std(), DR[:, j].std()
            per_pathway_rows.append(
                {
                    "cell_type": ct,
                    "pathway": pw,
                    "n_perts": DP.shape[0],
                    "pearson_across_perts": (
                        float(pearsonr(DP[:, j], DR[:, j])[0]) if sd_p > 0 and sd_r > 0 else np.nan
                    ),
                    "real_delta_sd": float(sd_r),
                    "pred_delta_sd": float(sd_p),
                }
            )
        print(f"      {ct}: {DP.shape[0]} perturbations, {n_ctrl} control cells", flush=True)

    print("[4/4] writing tables", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "pathway_delta_metrics_per_pert.csv", index=False)

    agg = (
        df.groupby("cell_type")
        .agg(
            n_perts=("pearson_delta", "size"),
            n_cells_ctrl=("n_cells_ctrl", "first"),
            pearson_delta_mean=("pearson_delta", "mean"),
            pearson_delta_median=("pearson_delta", "median"),
            pearson_delta_min=("pearson_delta", "min"),
            pearson_delta_max=("pearson_delta", "max"),
            spearman_delta_mean=("spearman_delta", "mean"),
            cosine_delta_mean=("cosine_delta", "mean"),
            mse_delta_mean=("mse_delta", "mean"),
            mae_delta_mean=("mae_delta", "mean"),
            real_delta_l2_mean=("real_delta_l2", "mean"),
            pred_delta_l2_mean=("pred_delta_l2", "mean"),
        )
        .reset_index()
        .sort_values("pearson_delta_mean", ascending=False)
    )
    agg.to_csv(outdir / "pathway_delta_metrics_per_celltype.csv", index=False)

    pd.DataFrame(per_pathway_rows).to_csv(outdir / "pathway_delta_metrics_per_pathway.csv", index=False)

    summary = {
        "kind": "cxp_pathway_delta_metrics_signed",
        "space": space,
        "checkpoint_step": args.checkpoint_step,
        "eval_dir": str(eval_dir),
        "n_cell_types": int(agg.shape[0]),
        "n_rows_per_pert": int(df.shape[0]),
        "pearson_delta_mean_overall": float(df["pearson_delta"].mean()),
        "pearson_delta_median_overall": float(df["pearson_delta"].median()),
        "pearson_delta_celltype_mean_of_means": float(agg["pearson_delta_mean"].mean()),
        "cosine_delta_mean_overall": float(df["cosine_delta"].mean()),
        "spearman_delta_mean_overall": float(df["spearman_delta"].mean()),
        "mse_delta_mean_overall": float(df["mse_delta"].mean()),
        **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in meta.items()},
    }
    (outdir / "pathway_delta_metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(agg.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
