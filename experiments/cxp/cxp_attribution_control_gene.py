#!/usr/bin/env python3
"""Step 0.7 positive control, GENE arm (X_state -> 2,000-gene decoder).

Differences from the CxP-arm script:

* observed expression comes from ``layers['counts']`` (the ``.X`` of the
  *_X_state.h5ad files is z-scaled to [-10, 10] and is NOT expression),
  normalised to ``--target-sum`` and log1p'd to match the arm's training space;
* predictions are read from ``.X`` of the inference output - the gene decoder
  emits genes directly, so there is no decoder matrix;
* the model's ``output_space`` is ``all``, so ``tx infer`` writes a
  (n, 2000) matrix into ``adata.X``.  The input therefore has to carry the
  arm's own 2,000-gene ``var``, not the dataset's 15k - a placeholder ``.X``
  is supplied and overwritten by the prediction;
* scoring is restricted to the genes the arm's panel and the dataset share
  (855 of 2,000 for Kang, 907 for GSE178429).

Upstream behaviour is kept intact (no signed-clip wrapper): the gene decoder
already rectifies and the [0, 14] clip is a verified no-op here.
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
from scipy.stats import spearmanr


def _sign_agree(d_pred, d_obs, k_frac=0.10):
    """Fraction of the top-|k_frac| strongest-moving observed features whose
    predicted delta carries the same sign.  Mirrors the top-10% sign-agreement
    metric in cxp_sign_concordance.py so attribution is scored on the same
    quantity as prediction."""
    import numpy as _np
    k = max(1, int(round(k_frac * d_obs.size)))
    idx = _np.argsort(-_np.abs(d_obs))[:k]
    return float((_np.sign(d_pred[idx]) == _np.sign(d_obs[idx])).mean())



def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-h5ad", required=True, help="*_X_state.h5ad with obsm['X_state'] and layers['counts']")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--cytokines-from", required=True)
    p.add_argument("--true-cytokine", required=True)
    p.add_argument("--control-label", default="control")
    p.add_argument("--model-control-label", default="PBS")
    p.add_argument("--embed-key", default="X_state")
    p.add_argument("--pert-col", default="cytokine")
    p.add_argument("--celltype-col", default="cell_type")
    p.add_argument("--counts-layer", default="counts")
    p.add_argument("--target-sum", type=float, default=1e4)
    p.add_argument("--max-ctrl-per-celltype", type=int, default=400)
    p.add_argument("--workdir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--min-arm", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def lognorm(counts, target_sum: float) -> np.ndarray:
    X = counts.toarray() if sp.issparse(counts) else np.asarray(counts)
    X = X.astype(np.float64)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    return np.log1p(X / tot * target_sum)


def main() -> None:
    a = parse_args()
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    panel = [str(g) for g in pickle.load(open(Path(a.model_dir) / "var_dims.pkl", "rb"))["gene_names"]]
    cyt = sorted({str(x) for x in np.load(a.cytokines_from, allow_pickle=True)["cytokines"]})
    if a.true_cytokine not in cyt:
        raise SystemExit(f"{a.true_cytokine!r} not among the {len(cyt)} evaluated cytokines")

    import torch
    pmap = {str(k) for k in torch.load(Path(a.model_dir) / "pert_onehot_map.pt", weights_only=False)}
    missing = sorted((set(cyt) | {a.model_control_label}) - pmap)
    if missing:
        raise SystemExit(f"labels absent from pert_onehot_map.pt (would hit the silent fallback): {missing}")

    src = ad.read_h5ad(a.source_h5ad)
    if a.counts_layer not in src.layers:
        raise SystemExit(f"no layers[{a.counts_layer!r}] - .X here is z-scaled, not expression")
    obs = src.obs.astype({a.pert_col: str, a.celltype_col: str})
    ctrl = obs[a.pert_col].to_numpy() == a.control_label
    cts = obs[a.celltype_col].to_numpy()

    shared = [g for g in panel if g in set(map(str, src.var_names))]
    print(f"[panel] {len(panel)} arm genes, {len(shared)} present in the dataset "
          f"({len(shared) / len(panel):.1%}); scoring on the shared set", flush=True)
    col_src = {g: i for i, g in enumerate(map(str, src.var_names))}
    col_pan = {g: i for i, g in enumerate(panel)}
    i_src = np.array([col_src[g] for g in shared])
    i_pan = np.array([col_pan[g] for g in shared])

    # ---------- observed signature, from counts ------------------------
    Lsub = lognorm(src.layers[a.counts_layer][:, i_src], a.target_sum)
    rows, obs_delta = [], {}
    for ct in sorted(pd.unique(cts)):
        m = cts == ct
        nc, ns = int((m & ctrl).sum()), int((m & ~ctrl).sum())
        if nc and ns:
            obs_delta[ct] = Lsub[m & ~ctrl].mean(0) - Lsub[m & ctrl].mean(0)
        rows.append(dict(cell_type=ct, n_ctrl=nc, n_stim=ns, scored=bool(min(nc, ns) >= a.min_arm)))
    arms = pd.DataFrame(rows)
    arms.to_csv(out / f"{a.label}_arm_sizes.csv", index=False)
    print(arms.to_string(index=False), flush=True)
    print(f"[observed] log1p(counts/sum*{a.target_sum:g}) mean {Lsub.mean():.4f} "
          f"max {Lsub.max():.4f} frac_zero {(Lsub == 0).mean():.4f}", flush=True)

    # ---------- control pool, capped per cell type ---------------------
    keep = []
    for ct in sorted(pd.unique(cts)):
        idx = np.where((cts == ct) & ctrl)[0]
        keep.append(idx if len(idx) <= a.max_ctrl_per_celltype
                    else rng.choice(idx, a.max_ctrl_per_celltype, replace=False))
    keep = np.sort(np.concatenate(keep))
    print(f"[controls] {len(keep)} of {int(ctrl.sum())} kept "
          f"(cap {a.max_ctrl_per_celltype}/cell type)", flush=True)

    base = ad.AnnData(
        X=np.zeros((len(keep), len(panel)), dtype=np.float32),   # placeholder; infer overwrites
        obs=obs.iloc[keep][[a.pert_col, a.celltype_col]].copy(),
        var=pd.DataFrame(index=pd.Index(panel, name=None)),
        obsm={a.embed_key: np.asarray(src.obsm[a.embed_key][keep], dtype=np.float32)},
    )
    base.obs[a.pert_col] = a.model_control_label
    base.obs_names = [f"c{i}" for i in range(base.n_obs)]
    blocks = [base]
    for c in cyt:
        k = base.copy()
        k.obs[a.pert_col] = c
        k.obs_names = [f"{n}__{c}" for n in base.obs_names]
        blocks.append(k)
    exp = ad.concat(blocks, axis=0)
    exp.obs[a.pert_col] = exp.obs[a.pert_col].astype(str)
    assert set(exp.obs[a.pert_col]) == set(cyt) | {a.model_control_label}
    in_path = work / f"{a.label}_input.h5ad"
    exp.write_h5ad(in_path)
    print(f"[expand] {exp.n_obs} rows = {base.n_obs} controls x ({len(cyt)} cytokines + control)", flush=True)
    del exp, blocks, base

    pred_path = work / f"{a.label}_pred.h5ad"
    cmd = [sys.executable, "-m", "state", "tx", "infer", "--model-dir", a.model_dir,
           "--checkpoint", a.checkpoint, "--adata", str(in_path), "--output", str(pred_path),
           "--embed-key", a.embed_key, "--pert-col", a.pert_col,
           "--control-pert", a.model_control_label, "--celltype-col", a.celltype_col,
           "--seed", str(a.seed)]
    print("[infer] " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(r.stdout[-3000:]); sys.stderr.write(r.stderr[-3000:])
    if r.returncode != 0:
        raise SystemExit(f"tx infer failed ({r.returncode})")
    if "not in mapping" in (r.stdout + r.stderr):
        raise SystemExit("tx infer fell back to the synthetic control one-hot")

    pred = ad.read_h5ad(pred_path)
    P = pred.X.toarray() if sp.issparse(pred.X) else np.asarray(pred.X, dtype=np.float64)
    print(f"[predict] X {P.shape} min {P.min():.4f} max {P.max():.4f} "
          f"frac_zero {(P == 0).mean():.4f} (clip ceiling 14 {'HIT' if P.max() >= 14 else 'not reached'})",
          flush=True)
    P = P[:, i_pan]
    pobs = pred.obs.astype({a.pert_col: str, a.celltype_col: str})
    pcts, pprt = pobs[a.celltype_col].to_numpy(), pobs[a.pert_col].to_numpy()

    res = []
    for ct, d_obs in obs_delta.items():
        m_ct = pcts == ct
        m_c = m_ct & (pprt == a.model_control_label)
        if not m_c.sum():
            continue
        pc = P[m_c].mean(0)
        for c in cyt:
            m_p = m_ct & (pprt == c)
            if not m_p.sum():
                continue
            d_pred = P[m_p].mean(0) - pc
            rho, p = spearmanr(d_pred, d_obs)
            res.append(dict(cell_type=ct, cytokine=c, rho=float(rho), p=float(p),
                            sa=_sign_agree(d_pred, d_obs),
                            n_genes=len(shared), n_ctrl_cells=int(m_c.sum())))
    df = pd.DataFrame(res)
    df["rank"] = df.groupby("cell_type")["rho"].rank(ascending=False, method="min").astype(int)
    df["rank_sa"] = df.groupby("cell_type")["sa"].rank(ascending=False, method="min").astype(int)
    df = df.merge(arms[["cell_type", "n_ctrl", "n_stim", "scored"]], on="cell_type", how="left")
    df.sort_values(["cell_type", "rank"]).to_csv(out / f"{a.label}_attribution.csv", index=False)

    summ = []
    for ct, g in df.groupby("cell_type"):
        t = g[g.cytokine == a.true_cytokine]
        if t.empty:
            continue
        o = g[g.cytokine != a.true_cytokine].rho
        summ.append(dict(cell_type=ct, true_cytokine=a.true_cytokine, rank=int(t["rank"].iloc[0]),
                         n_cytokines=int(len(g)), rho_true=float(t.rho.iloc[0]),
                         rho_others_mean=float(o.mean()), rho_others_p95=float(o.quantile(0.95)),
                         z_vs_others=float((t.rho.iloc[0] - o.mean()) / o.std(ddof=1))
                         if o.std(ddof=1) > 0 else np.nan,
                         frac_others_above=float((o >= t.rho.iloc[0]).mean()),
                         n_ctrl=int(t.n_ctrl.iloc[0]), n_stim=int(t.n_stim.iloc[0]),
                         scored=bool(t.scored.iloc[0]),
                         top1=str(g.sort_values("rho", ascending=False).cytokine.iloc[0]),
                         rank_sa=int(t["rank_sa"].iloc[0]),
                         sa_true=float(t.sa.iloc[0]),
                         sa_others_mean=float(g[g.cytokine != a.true_cytokine].sa.mean()),
                         sa_others_p95=float(g[g.cytokine != a.true_cytokine].sa.quantile(0.95)),
                         sa_margin=float(t.sa.iloc[0] - g[g.cytokine != a.true_cytokine].sa.mean()),
                         top1_sa=str(g.sort_values("sa", ascending=False).cytokine.iloc[0])))
    sdf = pd.DataFrame(summ).sort_values("rank")
    sdf.to_csv(out / f"{a.label}_control_summary.csv", index=False)
    print("\n################ POSITIVE CONTROL (gene arm): " + a.label)
    print(sdf.to_string(index=False), flush=True)

    sc = sdf[sdf.scored]
    pooled = df[df.cell_type.isin(sc.cell_type)].groupby("cytokine").rho.mean().sort_values(ascending=False)
    gate = dict(label=a.label, arm="gene", true_cytokine=a.true_cytokine,
                n_panel_genes=len(panel), n_shared_genes=len(shared),
                n_cell_types_scored=int(len(sc)),
                rank_median_scored=float(sc["rank"].median()) if len(sc) else None,
                rank_in_cM=int(sdf[sdf.cell_type == "CD14 Mono"]["rank"].iloc[0])
                if (sdf.cell_type == "CD14 Mono").any() else None,
                frac_scored_rank1=float((sc["rank"] == 1).mean()) if len(sc) else None,
                frac_scored_top3=float((sc["rank"] <= 3).mean()) if len(sc) else None,
                pooled_rank=int(list(pooled.index).index(a.true_cytokine) + 1),
                pooled_top5={k: round(float(v), 6) for k, v in pooled.head(5).items()},
                control_label_used=a.model_control_label, n_cytokines=len(cyt))
    (out / f"{a.label}_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
