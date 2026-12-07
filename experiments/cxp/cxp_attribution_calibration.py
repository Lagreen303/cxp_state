#!/usr/bin/env python3
"""Perez step 0.8 - attribution accuracy as a function of stratum size.

Replaces a hard cell-count floor with a measured expectation. For each
N in --sizes, Parse held-out (test2) PBS cells are subsampled to N PER CELL
TYPE, cloned across the 90 evaluated cytokines, run through the corrected
inference path, and scored with the same attribution metric as step 0.7:

    rank of the true cytokine among 90, by Spearman(delta_pred, delta_obs)

delta_obs is the real pseudobulk delta from the eval run's delta_tensors.npz
(real_delta, shape 18 x 90 x 666) - the same target the Perez study will use.

Subsampling happens BEFORE inference, not at the averaging step: the model is
set-based with cell_set_len 128, so a 20-cell stratum forms one short set and
behaves differently from 20 cells drawn out of a 500-cell pool. Upstream does
not pad a short final window - it runs it at its true size and samples control
basals with replacement - so small strata are genuinely noisier, which is the
effect this curve is meant to quantify.

The null for every stratum is the other 89 cytokines at that same N, so small
strata carry wide bands by construction rather than by assumption.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parse-test2", required=True)
    p.add_argument("--delta-tensors", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--decoder", required=True)
    p.add_argument("--infer-script", required=True)
    p.add_argument("--sizes", default="20,50,100,200,500,1000")
    p.add_argument("--control-pert", default="PBS")
    p.add_argument("--embed-key", default="X_cxp")
    p.add_argument("--pert-col", default="cytokine")
    p.add_argument("--celltype-col", default="cell_type")
    p.add_argument("--workdir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    sizes = [int(x) for x in a.sizes.split(",")]

    t = np.load(a.delta_tensors, allow_pickle=True)
    real = t["real_delta"]                      # (n_ct, n_cyt, n_path)
    ct_names = [str(x) for x in t["cell_types"]]
    cyts = [str(x) for x in t["cytokines"]]
    print(f"[target] real_delta {real.shape} | {len(ct_names)} cell types, {len(cyts)} cytokines",
          flush=True)

    W = np.load(a.decoder)
    import torch
    pmap = {str(k) for k in torch.load(Path(a.model_dir) / "pert_onehot_map.pt", weights_only=False)}
    missing = sorted((set(cyts) | {a.control_pert}) - pmap)
    if missing:
        raise SystemExit(f"labels absent from pert_onehot_map.pt: {missing}")

    src = ad.read_h5ad(a.parse_test2)
    obs = src.obs.astype({a.pert_col: str, a.celltype_col: str})
    ctrl = np.where(obs[a.pert_col].to_numpy() == a.control_pert)[0]
    cts_all = obs[a.celltype_col].to_numpy()
    pool = {ct: ctrl[cts_all[ctrl] == ct] for ct in ct_names}
    print("[pool] control cells per cell type: "
          + ", ".join(f"{k} {len(v)}" for k, v in sorted(pool.items())), flush=True)

    rows = []
    for N in sizes:
        rng = np.random.default_rng(a.seed + N)
        use = {ct: idx for ct, idx in pool.items() if len(idx) >= N}
        if not use:
            print(f"[N={N}] no cell type has {N} control cells; skipped", flush=True)
            continue
        take = np.sort(np.concatenate([rng.choice(idx, N, replace=False) for idx in use.values()]))
        base = src[take].copy()
        base.obs[a.pert_col] = a.control_pert
        base.obs_names = [f"c{i}" for i in range(base.n_obs)]
        blocks = [base]
        for cname in cyts:
            k = base.copy()
            k.obs[a.pert_col] = cname
            k.obs_names = [f"{n}__{cname}" for n in base.obs_names]
            blocks.append(k)
        exp = ad.concat(blocks, axis=0, join="inner")
        exp.obs[a.pert_col] = exp.obs[a.pert_col].astype(str)
        in_p, pr_p = work / f"cal_{N}_in.h5ad", work / f"cal_{N}_pred.h5ad"
        exp.write_h5ad(in_p)
        print(f"[N={N}] {len(use)} cell types x {N} cells x {len(cyts)}+1 = {exp.n_obs} rows",
              flush=True)
        del exp, blocks, base

        cmd = [sys.executable, a.infer_script, "--model-dir", a.model_dir,
               "--checkpoint", a.checkpoint, "--adata", str(in_p), "--output", str(pr_p),
               "--embed-key", a.embed_key, "--pert-col", a.pert_col,
               "--control-pert", a.control_pert, "--celltype-col", a.celltype_col,
               "--x-space", "signed", "--seed", str(a.seed), "--quiet"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-3000:] + r.stderr[-3000:])
            raise SystemExit(f"tx infer failed at N={N}")
        if "not in mapping" in (r.stdout + r.stderr):
            raise SystemExit(f"pert fallback fired at N={N}")

        pred = ad.read_h5ad(pr_p)
        Z = np.asarray(pred.obsm[a.embed_key], dtype=np.float64)
        Wl = W if W.shape[1] == Z.shape[1] else W.T
        pc = pred.obs[a.celltype_col].astype(str).to_numpy()
        pp = pred.obs[a.pert_col].astype(str).to_numpy()
        for ct in use:
            i_ct = ct_names.index(ct)
            m = pc == ct
            zc = Z[m & (pp == a.control_pert)].mean(0)
            dpred = np.stack([Wl @ (Z[m & (pp == cn)].mean(0) - zc) for cn in cyts])  # (90, 666)
            dobs = real[i_ct].astype(np.float64)                                       # (90, 666)
            # Spearman == Pearson on ranks; one (90, 90) matrix instead of 8,100 calls
            rp = rankdata(dpred, axis=1); ro = rankdata(dobs, axis=1)
            rp = (rp - rp.mean(1, keepdims=True)) / rp.std(1, keepdims=True)
            ro = (ro - ro.mean(1, keepdims=True)) / ro.std(1, keepdims=True)
            RHO = (rp @ ro.T) / dpred.shape[1]        # RHO[pred_k, obs_j]
            for j, cn in enumerate(cyts):
                if not np.any(dobs[j]):
                    continue
                rho = RHO[:, j]
                order = np.argsort(-rho)
                rank = int(np.where(order == j)[0][0]) + 1
                others = np.delete(rho, j)
                rows.append(dict(n_cells=N, cell_type=ct, true_cytokine=cn, rank=rank,
                                 rho_true=float(rho[j]), rho_others_mean=float(others.mean()),
                                 rho_others_p95=float(np.percentile(others, 95)),
                                 frac_others_above=float((others >= rho[j]).mean())))
        del pred, Z
        in_p.unlink(missing_ok=True); pr_p.unlink(missing_ok=True)
        done = pd.DataFrame(rows)
        done.to_csv(out / "calibration_raw.csv", index=False)
        s = done[done.n_cells == N]
        print(f"[N={N}] rank1 {(s['rank']==1).mean():.3f} | top5 {(s['rank']<=5).mean():.3f} "
              f"| median rank {s['rank'].median():.1f} | n pairs {len(s)}", flush=True)

    df = pd.DataFrame(rows)
    curve = (df.groupby("n_cells")
               .agg(n_pairs=("rank", "size"), n_cell_types=("cell_type", "nunique"),
                    frac_rank1=("rank", lambda x: float((x == 1).mean())),
                    frac_top5=("rank", lambda x: float((x <= 5).mean())),
                    frac_top10=("rank", lambda x: float((x <= 10).mean())),
                    median_rank=("rank", "median"),
                    mean_rho_true=("rho_true", "mean"),
                    mean_rho_others=("rho_others_mean", "mean"))
               .reset_index())
    curve.to_csv(out / "calibration_curve.csv", index=False)
    per_ct = (df.groupby(["n_cells", "cell_type"])
                .agg(frac_rank1=("rank", lambda x: float((x == 1).mean())),
                     frac_top5=("rank", lambda x: float((x <= 5).mean())),
                     median_rank=("rank", "median"))
                .reset_index())
    per_ct.to_csv(out / "calibration_curve_per_celltype.csv", index=False)
    print("\n" + curve.round(4).to_string(index=False), flush=True)
    (out / "calibration_meta.json").write_text(json.dumps(dict(
        sizes=sizes, n_cytokines=len(cyts), chance_rank1=1.0 / len(cyts),
        subsampled_before_inference=True, cell_set_len=128,
        partial_set_handling="upstream runs a short final window at its true size; "
                             "control basals are sampled with replacement, no padding",
        null="the other 89 cytokines at the same N"), indent=2) + "\n")


if __name__ == "__main__":
    main()
