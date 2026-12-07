#!/usr/bin/env python3
"""Step 0.7 positive control: does in-silico attribution recover the known cytokine?

Runs the identical attribution pipeline the Perez study will use, on a dataset
where the answer is known (Kang -> IFN-beta, GSE178429 -> IFN-gamma).

  observed  delta_obs(ct) = pseudobulk(stim) - pseudobulk(control), real scores
  predicted delta_pred(c, ct) = D (z_pred(c) - z_pred(control)), control cells only
  score     Spearman(delta_pred, delta_obs) over features, per cytokine x cell type

The null is the rho distribution of the other 89 cytokines: the label-permutation
null in cxp_sign_concordance.py needs >=2 perturbations per cell type and returns
n_draws 0 on single-perturbation data.

Both sides of delta_pred use the model's own control prediction, matching the
"each side uses its own control" convention in cxp_pathway_delta_metrics.py.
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
    p.add_argument("--raw-h5ad", required=True, help="scored+encoded h5ad (.X real scores, obsm latent)")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--decoder", required=True, help="decoder_weight.npy, (n_features, n_latent)")
    p.add_argument("--cytokines-from", required=True, help="delta_tensors.npz defining the evaluated cytokines")
    p.add_argument("--true-cytokine", required=True)
    p.add_argument("--control-label", default="control",
                   help="control label as it appears in --raw-h5ad")
    p.add_argument("--model-control-label", default="PBS",
                   help="control label as the model knows it (key in pert_onehot_map.pt)")
    p.add_argument("--embed-key", default="X_cxp")
    p.add_argument("--pert-col", default="cytokine")
    p.add_argument("--celltype-col", default="cell_type")
    p.add_argument("--infer-script", required=True)
    p.add_argument("--save-deltas", default=None, help="npz path for the 90 predicted delta vectors")
    p.add_argument("--workdir", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--min-arm", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reuse-prediction", action="store_true")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    work = Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)

    cyt = [str(x) for x in np.load(a.cytokines_from, allow_pickle=True)["cytokines"]]
    cyt = sorted(set(cyt))
    if a.true_cytokine not in cyt:
        raise SystemExit(f"{a.true_cytokine!r} not among the {len(cyt)} evaluated cytokines")

    # Upstream _infer.py silently substitutes a synthetic unit vector for any label
    # missing from pert_onehot_map.pt ("using control fallback one-hot").  With ESM2
    # features (pert_dim 2560) that vector is not PBS and not any protein, so a missed
    # lookup corrupts every delta rather than erroring.  Refuse to run on a miss.
    import torch
    pmap = {str(k) for k in torch.load(
        str(Path(a.model_dir) / "pert_onehot_map.pt"), weights_only=False).keys()}
    need = set(c for c in cyt if c != a.control_label) | {a.model_control_label}
    missing = sorted(need - pmap)
    if missing:
        raise SystemExit(f"{len(missing)} label(s) absent from pert_onehot_map.pt, which would "
                         f"trigger the silent fallback: {missing}")
    print(f"[pert map] all {len(need)} labels resolve, control -> {a.model_control_label!r}", flush=True)
    print(f"[cytokines] requesting {len(cyt)} evaluated cytokines (NOT the one-hot map, "
          f"which carries extras that were never evaluated)", flush=True)

    adata = ad.read_h5ad(a.raw_h5ad)
    obs = adata.obs.astype({a.pert_col: str, a.celltype_col: str})
    X = np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X, dtype=np.float64)
    feat = np.asarray(adata.var_names.astype(str))
    ctrl_mask = (obs[a.pert_col].to_numpy() == a.control_label)
    stim_mask = ~ctrl_mask
    print(f"[load] {adata.shape} | controls {ctrl_mask.sum()} | stimulated {stim_mask.sum()}", flush=True)

    # ---------- observed signature -------------------------------------
    cts = obs[a.celltype_col].to_numpy()
    rows = []
    obs_delta = {}
    for ct in sorted(pd.unique(cts)):
        m = cts == ct
        nc, ns = int((m & ctrl_mask).sum()), int((m & stim_mask).sum())
        if nc == 0 or ns == 0:
            rows.append(dict(cell_type=ct, n_ctrl=nc, n_stim=ns, scored=False)); continue
        obs_delta[ct] = X[m & stim_mask].mean(0) - X[m & ctrl_mask].mean(0)
        rows.append(dict(cell_type=ct, n_ctrl=nc, n_stim=ns, scored=bool(min(nc, ns) >= a.min_arm)))
    arms = pd.DataFrame(rows)
    arms.to_csv(out / f"{a.label}_arm_sizes.csv", index=False)
    print(arms.to_string(index=False), flush=True)

    # ---------- expand controls, one clone per evaluated cytokine -------
    pred_path = work / f"{a.label}_pred.h5ad"
    if not (a.reuse_prediction and pred_path.exists()):
        src = adata[ctrl_mask].copy()
        src.obs[a.pert_col] = a.model_control_label
        blocks = [src]
        for c in cyt:
            if c == a.model_control_label:
                continue
            k = src.copy()
            k.obs[a.pert_col] = c
            k.obs_names = [f"{n}__{c}" for n in k.obs_names]
            blocks.append(k)
        exp = ad.concat(blocks, axis=0, join="inner")
        exp.obs[a.pert_col] = exp.obs[a.pert_col].astype(str)
        got = set(exp.obs[a.pert_col].unique()) - {a.model_control_label}
        assert got == set(c for c in cyt if c != a.control_label), "pert set mismatch after expansion"
        in_path = work / f"{a.label}_input.h5ad"
        exp.write_h5ad(in_path)
        print(f"[expand] {exp.n_obs} rows = {src.n_obs} controls x {len(got)} cytokines + controls", flush=True)
        del exp, blocks

        cmd = [sys.executable, a.infer_script, "--model-dir", a.model_dir, "--checkpoint", a.checkpoint,
               "--adata", str(in_path), "--output", str(pred_path), "--embed-key", a.embed_key,
               "--pert-col", a.pert_col, "--control-pert", a.model_control_label,
               "--celltype-col", a.celltype_col, "--x-space", "signed", "--seed", str(a.seed)]
        print("[infer] " + " ".join(cmd), flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(r.stdout[-4000:]); sys.stderr.write(r.stderr[-4000:])
        if r.returncode != 0:
            raise SystemExit(f"tx infer failed ({r.returncode})")
        if "not in mapping" in (r.stdout + r.stderr):
            raise SystemExit("tx infer fell back to the synthetic control one-hot - "
                             "a perturbation label did not resolve")

    pred = ad.read_h5ad(pred_path)
    Z = np.asarray(pred.obsm[a.embed_key], dtype=np.float64)
    assert (Z < 0).mean() > 0, "predicted latent has no negative mass - the clip fired"
    print(f"[predict] z {Z.shape} frac_neg {(Z < 0).mean():.4f}", flush=True)
    W = np.load(a.decoder)
    if W.shape[1] != Z.shape[1]:
        W = W.T
    pobs = pred.obs.astype({a.pert_col: str, a.celltype_col: str})
    pcts, pprt = pobs[a.celltype_col].to_numpy(), pobs[a.pert_col].to_numpy()

    # ---------- score ---------------------------------------------------
    res = []
    dstore = {}
    for ct, d_obs in obs_delta.items():
        m_ct = pcts == ct
        m_c = m_ct & (pprt == a.model_control_label)
        if m_c.sum() == 0:
            continue
        zc = Z[m_c].mean(0)
        for c in cyt:
            if c == a.control_label:
                continue
            m_p = m_ct & (pprt == c)
            if m_p.sum() == 0:
                continue
            d_pred = W @ (Z[m_p].mean(0) - zc)
            dstore[(ct, c)] = np.asarray(d_pred, dtype=np.float32)
            rho, p = spearmanr(d_pred, d_obs)
            res.append(dict(cell_type=ct, cytokine=c, rho=float(rho), p=float(p),
                            sa=_sign_agree(d_pred, d_obs),
                            n_ctrl_cells=int(m_c.sum())))
    if a.save_deltas:
        cts_s = sorted(obs_delta)
        cyt_s = [x for x in cyt if x != a.control_label]
        Pm = np.full((len(cts_s), len(cyt_s), len(W)), np.nan, dtype=np.float32)
        for i, ct in enumerate(cts_s):
            for j, cc in enumerate(cyt_s):
                if (ct, cc) in dstore:
                    Pm[i, j] = dstore[(ct, cc)]
        Om = np.stack([np.asarray(obs_delta[ct], dtype=np.float32) for ct in cts_s])
        np.savez_compressed(a.save_deltas, pred_delta=Pm, obs_delta=Om,
                            cell_types=np.array(cts_s, dtype=object),
                            cytokines=np.array(cyt_s, dtype=object))
        print(f"[save-deltas] {a.save_deltas} pred {Pm.shape} obs {Om.shape}", flush=True)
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
        others = g[g.cytokine != a.true_cytokine].rho
        summ.append(dict(cell_type=ct, true_cytokine=a.true_cytokine,
                         rank=int(t["rank"].iloc[0]), n_cytokines=int(len(g)),
                         rho_true=float(t.rho.iloc[0]),
                         rho_others_mean=float(others.mean()),
                         rho_others_p95=float(others.quantile(0.95)),
                         z_vs_others=float((t.rho.iloc[0] - others.mean()) / others.std(ddof=1))
                         if others.std(ddof=1) > 0 else np.nan,
                         frac_others_above=float((others >= t.rho.iloc[0]).mean()),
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
    print("\n################ POSITIVE CONTROL: " + a.label)
    print(sdf.to_string(index=False), flush=True)
    sc = sdf[sdf.scored]
    gate = dict(label=a.label, true_cytokine=a.true_cytokine,
                n_cell_types_scored=int(len(sc)),
                rank_median_scored=float(sc["rank"].median()) if len(sc) else None,
                rank_in_cM=int(sdf[sdf.cell_type == "CD14 Mono"]["rank"].iloc[0])
                if (sdf.cell_type == "CD14 Mono").any() else None,
                frac_scored_rank1=float((sc["rank"] == 1).mean()) if len(sc) else None,
                frac_scored_top3=float((sc["rank"] <= 3).mean()) if len(sc) else None)
    (out / f"{a.label}_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
