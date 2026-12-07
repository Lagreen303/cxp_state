#!/usr/bin/env python3
"""cell-eval metrics on the X_state + gene-decoder arm's gene-space output.

The CxP latent arm could not use cell-eval at all: cell_eval.utils.guess_is_lognorm
raises unconditionally on min < 0, so signed pathway scores are rejected. This arm's
output is non-negative log1p expression, so the full MetricsEvaluator profile runs
natively and gives the DE-based metrics the hand-rolled delta scripts do not cover.

tx predict writes adata_{pred,real} without a var, so gene symbols are restored from
var_dims.pkl before anything else; without that every DE table would be keyed on
positional indices.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path

import anndata as ad
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--var-names-pkl", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pert-col", default="cytokine")
    ap.add_argument("--cell-type-key", default="cell_type")
    ap.add_argument("--control-pert", default="PBS")
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--min-cells", type=int, default=0,
                    help="skip cell types with fewer than this many control cells")
    args = ap.parse_args()

    ev = Path(args.eval_dir)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    adata_pred = ad.read_h5ad(ev / "adata_pred.h5ad")
    adata_real = ad.read_h5ad(ev / "adata_real.h5ad")
    with open(args.var_names_pkl, "rb") as fh:
        gene_names = [str(g) for g in pickle.load(fh)["gene_names"]]
    if len(gene_names) != adata_real.n_vars:
        raise SystemExit(f"gene_names n={len(gene_names)} != n_vars={adata_real.n_vars}")
    adata_pred.var_names = gene_names
    adata_real.var_names = gene_names
    # obsm carries the 2,058-d X_state head; cell-eval has no use for it and it
    # doubles the memory of every per-cell-type split.
    adata_pred.obsm.clear(); adata_real.obsm.clear()
    logger.info("pred %s real %s | X_real min %.4f max %.4f",
                adata_pred.shape, adata_real.shape,
                float(adata_real.X.min()), float(adata_real.X.max()))

    from cell_eval import MetricsEvaluator
    from cell_eval.utils import split_anndata_on_celltype

    ct_real = split_anndata_on_celltype(adata=adata_real, celltype_col=args.cell_type_key)
    ct_pred = split_anndata_on_celltype(adata=adata_pred, celltype_col=args.cell_type_key)
    del adata_pred, adata_real

    done, skipped = {}, {}
    for ct in sorted(ct_real):
        r, p = ct_real[ct], ct_pred[ct]
        n_ctrl = int((r.obs[args.pert_col].astype(str) == args.control_pert).sum())
        if n_ctrl == 0:
            skipped[ct] = f"no {args.control_pert} controls"; continue
        if n_ctrl < args.min_cells:
            skipped[ct] = f"{n_ctrl} control cells < --min-cells {args.min_cells}"; continue
        logger.info("cell type %s: %d cells, %d controls", ct, r.n_obs, n_ctrl)
        try:
            MetricsEvaluator(
                adata_pred=p, adata_real=r,
                control_pert=args.control_pert, pert_col=args.pert_col,
                outdir=str(out), prefix=ct,
                pdex_kwargs=dict(exp_post_agg=True, is_log1p=True),
                num_threads=args.num_threads,
                allow_discrete=False,
            ).compute(profile="full",
                      skip_metrics=["pearson_edistance", "clustering_agreement"])
            done[ct] = "ok"
        except Exception as exc:                      # noqa: BLE001
            skipped[ct] = f"{type(exc).__name__}: {exc}"
            logger.warning("cell type %s failed: %s", ct, exc)

    manifest = {"kind": "xstate_gene_celleval", "eval_dir": str(ev),
                "outdir": str(out), "profile": "full",
                "pdex_kwargs": {"exp_post_agg": True, "is_log1p": True},
                "allow_discrete": False,
                "cell_types": done, "skipped_cell_types": skipped}
    (out / "celleval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
