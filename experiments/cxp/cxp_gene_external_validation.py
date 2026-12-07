#!/usr/bin/env python3
"""Gene-arm (X_state -> 2,000-gene decoder) external validation on Kang / GSE178429.

This is the straight prediction task, not the 90-cytokine attribution control:
every cell is predicted under its own observed perturbation label, and the
predicted per-cell-type delta is compared with the observed one.

    observed   delta_obs(ct) = mean(log1p-norm counts | stim) - mean(... | control)
    predicted  delta_pred(ct) = mean(pred .X | stim) - mean(pred .X | control)

Metric definitions follow cxp_pathway_delta_metrics.py / cxp_sign_concordance.py
so the numbers sit beside the CxP arm's; the gene-arm reimplementation of
pearson_delta was cross-checked against cell-eval (0.16197 vs 0.16188).

Dataset specifics handled here:
  * .X of the *_X_state.h5ad files is z-scaled, NOT expression - counts come
    from layers['counts'];
  * the arm's output_space is 'all', so tx infer writes (n, 2000) into .X and
    the input must carry the arm's own 2,000-gene var;
  * only 855 (Kang) / 907 (GSE178429) of the 2,000 panel genes exist in these
    datasets, so every metric is computed on the shared set and n is reported;
  * control cells are relabelled to the model's own control key (PBS) - the
    label 'control' is absent from pert_onehot_map.pt and upstream would
    silently substitute a synthetic unit vector.

The sign-concordance null is a feature-permutation null (shuffle delta_pred
across genes): with a single perturbation the donor-label permutation in
cxp_sign_concordance.py yields n_draws 0.
"""

from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-h5ad", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stim-label", required=True, help="e.g. IFN-beta")
    p.add_argument("--control-label", default="control")
    p.add_argument("--model-control-label", default="PBS")
    p.add_argument("--embed-key", default="X_state")
    p.add_argument("--pert-col", default="cytokine")
    p.add_argument("--celltype-col", default="cell_type")
    p.add_argument("--counts-layer", default="counts")
    p.add_argument("--target-sum", type=float, default=1e4)
    p.add_argument("--top-pcts", default="1,5,10")
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--min-arm", type=int, default=150)
    p.add_argument("--workdir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--panel-var", default=None)
    p.add_argument("--panel-top-k", type=int, default=None)
    return p.parse_args()


def lognorm(counts, target_sum: float) -> np.ndarray:
    X = (counts.toarray() if sp.issparse(counts) else np.asarray(counts)).astype(np.float64)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    return np.log1p(X / tot * target_sum)


def sign_block(dp: np.ndarray, do: np.ndarray, pcts, rng, n_perm: int) -> dict:
    """Sign agreement among the strongest-moving features, with a null."""
    out = {}
    order = np.argsort(-np.abs(do))
    for pct in pcts:
        k = max(1, int(round(len(do) * pct / 100.0)))
        idx = order[:k]
        agree = float((np.sign(dp[idx]) == np.sign(do[idx])).mean())
        if n_perm:
            null = np.empty(n_perm)
            for i in range(n_perm):
                null[i] = (np.sign(rng.permutation(dp)[idx]) == np.sign(do[idx])).mean()
            out[f"sign_agree_top{pct}pct"] = agree
            out[f"sign_null_mean_top{pct}pct"] = float(null.mean())
            out[f"sign_z_top{pct}pct"] = float((agree - null.mean()) / null.std(ddof=1)) \
                if null.std(ddof=1) > 0 else np.nan
            out[f"sign_p_top{pct}pct"] = float((null >= agree).mean())
        else:
            out[f"sign_agree_top{pct}pct"] = agree
    out["sign_agree_all"] = float((np.sign(dp) == np.sign(do)).mean())
    return out


def main() -> None:
    a = parse_args()
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    pcts = [float(x) for x in a.top_pcts.split(",")]

    panel = [str(g) for g in pickle.load(open(Path(a.model_dir) / "var_dims.pkl", "rb"))["gene_names"]]
    import torch
    pmap = {str(k) for k in torch.load(Path(a.model_dir) / "pert_onehot_map.pt", weights_only=False)}
    for lab in (a.stim_label, a.model_control_label):
        if lab not in pmap:
            raise SystemExit(f"{lab!r} absent from pert_onehot_map.pt (silent-fallback risk)")
    print(f"[pert map] {a.stim_label!r} and {a.model_control_label!r} both resolve", flush=True)

    src = ad.read_h5ad(a.source_h5ad)
    if a.counts_layer not in src.layers:
        raise SystemExit(f"no layers[{a.counts_layer!r}]; .X here is z-scaled, not expression")
    obs = src.obs.astype({a.pert_col: str, a.celltype_col: str})
    ctrl = obs[a.pert_col].to_numpy() == a.control_label
    cts = obs[a.celltype_col].to_numpy()

    shared = [g for g in panel if g in set(map(str, src.var_names))]
    i_src = np.array([{g: i for i, g in enumerate(map(str, src.var_names))}[g] for g in shared])
    i_pan = np.array([{g: i for i, g in enumerate(panel)}[g] for g in shared])
    print(f"[panel] {len(shared)} of {len(panel)} arm genes present ({len(shared)/len(panel):.1%})", flush=True)

    if a.panel_var and a.panel_top_k:
        _v = np.load(a.panel_var)
        if len(_v) != len(panel):
            raise SystemExit(f'panel-var length {len(_v)} != panel {len(panel)}')
        _ord = np.argsort(-_v[i_pan])
        _sel = np.sort(_ord[:a.panel_top_k])
        shared = [shared[t] for t in _sel]
        i_src = i_src[_sel]; i_pan = i_pan[_sel]
        print(f'[panel-topk] top {a.panel_top_k} by train2 variance among the '
              f'{len(_ord)} genes present here -> {len(shared)} scored', flush=True)

    L = lognorm(src.layers[a.counts_layer][:, i_src], a.target_sum)

    # ---- predict every cell under its own observed label -------------
    inp = ad.AnnData(
        X=np.zeros((src.n_obs, len(panel)), dtype=np.float32),
        obs=obs[[a.pert_col, a.celltype_col]].copy(),
        var=pd.DataFrame(index=pd.Index(panel)),
        obsm={a.embed_key: np.asarray(src.obsm[a.embed_key], dtype=np.float32)},
    )
    inp.obs[a.pert_col] = np.where(ctrl, a.model_control_label, obs[a.pert_col].to_numpy())
    inp.obs_names = [f"c{i}" for i in range(inp.n_obs)]
    in_path = work / f"{a.label}_input.h5ad"
    inp.write_h5ad(in_path)
    pred_path = work / f"{a.label}_pred.h5ad"
    cmd = [sys.executable, "-m", "state", "tx", "infer", "--model-dir", a.model_dir,
           "--checkpoint", a.checkpoint, "--adata", str(in_path), "--output", str(pred_path),
           "--embed-key", a.embed_key, "--pert-col", a.pert_col,
           "--control-pert", a.model_control_label, "--celltype-col", a.celltype_col,
           "--seed", str(a.seed)]
    print("[infer] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout[-2500:]); sys.stderr.write(r.stderr[-2500:])
    if r.returncode != 0:
        raise SystemExit(f"tx infer failed ({r.returncode})")
    if "not in mapping" in (r.stdout + r.stderr):
        raise SystemExit("tx infer hit the synthetic control fallback")

    pred = ad.read_h5ad(pred_path)
    P = (pred.X.toarray() if sp.issparse(pred.X) else np.asarray(pred.X, dtype=np.float64))[:, i_pan]
    pprt = pred.obs[a.pert_col].astype(str).to_numpy()
    print(f"[predict] {pred.shape} | X on shared genes min {P.min():.4f} max {P.max():.4f}", flush=True)

    rows = []
    for ct in sorted(pd.unique(cts)):
        m = cts == ct
        mc, ms = m & ctrl, m & ~ctrl
        nc, ns = int(mc.sum()), int(ms.sum())
        if nc == 0 or ns == 0:
            continue
        d_obs = L[ms].mean(0) - L[mc].mean(0)
        d_pred = P[m & (pprt == a.stim_label)].mean(0) - P[m & (pprt == a.model_control_label)].mean(0)
        rec = dict(cell_type=ct, n_ctrl=nc, n_stim=ns, n_genes=len(shared),
                   scored=bool(min(nc, ns) >= a.min_arm),
                   pearson_delta=float(pearsonr(d_pred, d_obs)[0]),
                   spearman_delta=float(spearmanr(d_pred, d_obs)[0]),
                   cosine_delta=float(d_pred @ d_obs / (np.linalg.norm(d_pred) * np.linalg.norm(d_obs))),
                   mse_delta=float(np.mean((d_pred - d_obs) ** 2)),
                   mae_delta=float(np.mean(np.abs(d_pred - d_obs))),
                   real_delta_l2=float(np.linalg.norm(d_obs)),
                   pred_delta_l2=float(np.linalg.norm(d_pred)))
        rec["pred_over_real_l2"] = rec["pred_delta_l2"] / rec["real_delta_l2"]
        rec.update(sign_block(d_pred, d_obs, pcts, rng, a.n_perm))
        rows.append(rec)
    df = pd.DataFrame(rows).sort_values("pearson_delta", ascending=False)
    df.to_csv(out / f"{a.label}_gene_external_per_celltype.csv", index=False)
    print(df.drop(columns=[c for c in df.columns if c.startswith("sign_null") or c.startswith("sign_p")])
            .round(4).to_string(index=False), flush=True)

    sc = df[df.scored]
    summ = dict(label=a.label, arm="gene", stim=a.stim_label,
                n_panel_genes=len(panel), n_shared_genes=len(shared),
                n_cell_types_all=int(len(df)), n_cell_types_scored=int(len(sc)),
                min_arm=a.min_arm, n_perm=a.n_perm)
    for name, sub in (("all", df), ("scored", sc)):
        if not len(sub):
            continue
        summ[f"pearson_delta_mean_{name}"] = float(sub.pearson_delta.mean())
        summ[f"spearman_delta_mean_{name}"] = float(sub.spearman_delta.mean())
        summ[f"cosine_delta_mean_{name}"] = float(sub.cosine_delta.mean())
        summ[f"pred_over_real_l2_mean_{name}"] = float(sub.pred_over_real_l2.mean())
        for pct in pcts:
            summ[f"sign_agree_top{pct}pct_mean_{name}"] = float(sub[f"sign_agree_top{pct}pct"].mean())
            summ[f"sign_null_top{pct}pct_mean_{name}"] = float(sub[f"sign_null_mean_top{pct}pct"].mean())
    (out / f"{a.label}_gene_external_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
