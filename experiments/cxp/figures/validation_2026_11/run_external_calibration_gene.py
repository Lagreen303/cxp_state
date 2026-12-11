#!/usr/bin/env python
"""External calibration in GENE space - the missing half of run_external_calibration.py.

The TF script could not be extended by replotting: it has no gene baseline fits and no
external gene control/DE layer. This builds both.

  observed expression   source h5ad counts layer -> normalize_total(1e4) + log1p,
                        mapped onto the 2,000-gene model panel. The *_input.h5ad files
                        in the eval dirs are NOT usable - their X is all zeros (they
                        carry obsm['X_state'], the model input). Source rows are
                        POSITIONALLY aligned to the prediction (verified: cell_type
                        sequences identical).
  predictions           <ds>_pred.h5ad, already on the panel axis
  baselines             built from controls_gene_internal.npz mu_train (18,90,2000) and
                        mu_train_ctrl (18,2000), exactly as cxp_baseline_fits.npz is for
                        regulons: d_match = mu_train - mu_train_ctrl, then cytokine mean,
                        cell-type mean and additive
  panels                "gene_2000"  = all panel genes shared with the source dataset
                        "gene_666"   = top 666 of those by train2 variance, which is the
                        definition used by the original gene runs (--panel-var + top-k)

Outputs external_calibration_gene.csv and external_drf_gene.csv, same columns as the
TF-space pair so the two can be concatenated.
"""
import os, sys, pickle
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import (mse, mae, wmse, wmae, pearson, r2_on_deltas, deg_weights,
                                      interpolation_alpha, interpolated_duplicate,
                                      sign_agreement, drf)
D   = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
G   = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/gene"
VAR = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_internal_results/cxp_pathway_666/top666_full_s30000/train2_gene_var.npy"
MODEL_DIR = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/parse_x_state/runs/run_X_state_gene_decoder_allcyto_donor_full_v012"
SEED, MIN_CTRL, MIN_HALF, TOPK = 20261202, 50, 10, 666
DATA = "/iridisfs/ddnb/Luke/data"
SETS = {
 "Kang GSE96583": (f"{DATA}/GSE96583_Kang/clustering/GSE96583_batch2_IFNbeta_clustered_manual_annotated_X_state.h5ad",
                   f"{G}/gene_external_full_v012/work/kang_pred.h5ad", "IFN-beta"),
 "GSE178429":     (f"{DATA}/GSE178429_IFN-y_PBMCs/GSE178429_PBMCs_IFN_Control_1h6h_fullgene_v2_xstate_v2.h5ad",
                   f"{G}/gene_model_ext_v2/work_gse178429_p2000/gse178429_p2000_pred.h5ad", "IFN-gamma"),
 "GSE205095":     (f"{DATA}/GSE205095_TNFa_JIA/GSE205095_harmonised_fullgene_xstate_v2.h5ad",
                   f"{G}/gene_model_ext_v2/work_gse205095_p2000/gse205095_p2000_pred.h5ad", "TNF-alpha"),
 "GSE289019":     (f"{DATA}/GSE289019_TNFa_RA/GSE289019_harmonised_fullgene_xstate_v2.h5ad",
                   f"{G}/gene_model_ext_v2/work_gse289019_p2000/gse289019_p2000_pred.h5ad", "TNF-alpha"),
 "GSE233917":     (f"{DATA}/GSE233917_IL11_MS/GSE233917_harmonised_fullgene_xstate_v2.h5ad",
                   f"{G}/gene_model_ext_v2/work_gse233917_p2000/gse233917_p2000_pred.h5ad", "IL-11"),
}

panel = [str(g) for g in pickle.load(open(os.path.join(MODEL_DIR, "var_dims.pkl"), "rb"))["gene_names"]]
C = np.load(f"{D}/controls_gene_internal.npz", allow_pickle=True)
feat = [str(x) for x in C["features"]]
assert feat == panel, f"feature axis mismatch: {len(feat)} vs {len(panel)}"
fcts = [str(x) for x in C["cell_types"]]; fcys = [str(x) for x in C["cytokines"]]
d_match = C["mu_train"] - C["mu_train_ctrl"][:, None, :]          # (18, 90, 2000)
d_cyto  = d_match.mean(0)                                          # (90, 2000)
d_ct    = d_match.mean(1)                                          # (18, 2000)
d_glob  = d_match.reshape(-1, d_match.shape[-1]).mean(0)           # (2000,)
d_add   = d_ct[:, None, :] + d_cyto[None, :, :] - d_glob[None, None, :]
gvar    = np.load(VAR)
assert len(gvar) == len(panel)
print(f"panel {len(panel)} genes | baselines from mu_train {d_match.shape}", flush=True)

def dense(A):
    return np.asarray(A.todense()) if sp.issparse(A) else np.asarray(A)

rows, drows = [], []
for ds, (src_p, pred_p, cyto) in SETS.items():
    P = ad.read_h5ad(pred_p)
    if list(map(str, P.var_names)) != panel:
        ix = [list(map(str, P.var_names)).index(g) for g in panel]
        XP = dense(P.X)[:, ix]
    else:
        XP = dense(P.X)
    S = ad.read_h5ad(src_p)
    assert S.n_obs == P.n_obs, f"{ds}: row count differs ({S.n_obs} vs {P.n_obs})"
    # Rows are positionally aligned, but the column holding the harmonised labels differs
    # by dataset (Kang keeps them in cell_type_manual_v1 after the CD4 naive/memory fix).
    _pc = P.obs["cell_type"].astype(str).to_numpy()
    _hit = None
    for _c in ("cell_type", "cell_type_manual_v1", "cell_type_parse_v2_mv"):
        if _c in S.obs.columns:
            _sv = S.obs[_c].astype(str).to_numpy()
            if _sv.shape == _pc.shape and (_sv == _pc).all():
                _hit = _c; break
    assert _hit is not None, f"{ds}: no obs column aligns positionally with the prediction"
    print(f"[{ds}] aligned on source column '{_hit}'", flush=True)
    A = ad.AnnData(S.layers["counts"].copy(), obs=S.obs.copy(), var=S.var.copy())
    sc.pp.normalize_total(A, target_sum=1e4); sc.pp.log1p(A)
    svar = list(map(str, A.var_names)); pos = {g: i for i, g in enumerate(svar)}
    shared = [g for g in panel if g in pos]
    i_pan = np.array([panel.index(g) for g in shared]); i_src = np.array([pos[g] for g in shared])
    XR = np.zeros((A.n_obs, len(panel)), dtype=np.float32)
    XR[:, i_pan] = dense(A[:, i_src].X)
    del A, S
    lab = P.obs["cytokine"].astype(str).to_numpy()
    ct  = np.asarray(P.obs["cell_type"].astype(str).to_numpy(), dtype="U64")
    ct  = np.char.replace(ct, "/", "_")
    ctrl_lab = "PBS" if (lab == "PBS").any() else "control"
    order = np.argsort(-gvar[i_pan])[:TOPK]
    PANELS = {"gene_2000": i_pan, "gene_666": np.sort(i_pan[order])}
    print(f"[{ds}] {len(shared)} of {len(panel)} panel genes shared; "
          f"gene_666 uses {len(PANELS['gene_666'])}", flush=True)
    if cyto not in fcys:
        print(f"[{ds}] {cyto} not in training vocabulary -- skipped", flush=True); continue
    jc = fcys.index(cyto)
    for pname, cols in PANELS.items():
        rng = np.random.default_rng(SEED)
        for t in sorted(set(ct.tolist())):
            if t not in fcts: continue
            it = fcts.index(t)
            ci = np.where((ct == t) & (lab == ctrl_lab))[0]
            ti = np.where((ct == t) & (lab == cyto))[0]
            if len(ci) < MIN_CTRL or len(ti) < 2 * MIN_HALF: continue
            perm = rng.permutation(len(ti)); gt_i, td_i = ti[perm[len(ti)//2:]], ti[perm[:len(ti)//2]]
            if min(len(gt_i), len(td_i)) < MIN_HALF: continue
            R_, P_ = XR[:, cols], XP[:, cols]
            c0, y, mtd = R_[ci].mean(0), R_[gt_i].mean(0), R_[td_i].mean(0)
            names = [panel[k] for k in cols]
            pv, scr = {}, {}
            for tag, idx in (("gt", gt_i), ("td", td_i)):
                AA = ad.AnnData(np.vstack([R_[idx], R_[ci]]),
                                obs=pd.DataFrame({"g": ["p"]*len(idx) + ["c"]*len(ci)}),
                                var=pd.DataFrame(index=names))
                AA.obs["g"] = AA.obs["g"].astype("category")
                sc.tl.rank_genes_groups(AA, "g", groups=["p"], reference="c", method="wilcoxon")
                r_ = AA.uns["rank_genes_groups"]; nm = np.asarray(r_["names"]["p"])
                o = np.array([names.index(g) for g in nm])
                a_ = np.empty(len(names)); b_ = np.empty(len(names))
                a_[o] = np.asarray(r_["pvals_adj"]["p"]); b_[o] = np.asarray(r_["scores"]["p"])
                pv[tag], scr[tag] = a_, b_
            w = deg_weights(scr["gt"]); alpha = interpolation_alpha(pv["td"])
            yneg = c0 + d_cyto[jc][cols]
            ypos = interpolated_duplicate(mtd, yneg, alpha)
            p_model = c0 + (P_[gt_i].mean(0) - P_[ci].mean(0))     # D6-anchored, as the TF script now is
            PRED = {"gene model": p_model, "technical duplicate": mtd,
                    "interpolated duplicate": ypos, "cytokine mean": yneg,
                    "matched training lookup": c0 + d_match[it, jc][cols],
                    "cell-type mean": c0 + d_ct[it][cols],
                    "additive": c0 + d_add[it, jc][cols], "control baseline": c0.copy()}
            for nm_, q in PRED.items():
                rows.append(dict(dataset=ds, space=pname, cytokine=cyto, cell_type=t, predictor=nm_,
                                 n_ctrl=len(ci), n_gt=len(gt_i), n_td=len(td_i), n_feat=len(cols),
                                 n_sig=int((pv["gt"] < 0.05).sum()),
                                 MSE=mse(q, y), MAE=mae(q, y), WMSE=wmse(q, y, w), WMAE=wmae(q, y, w),
                                 R2_dCtrl=r2_on_deltas(y - c0, q - c0),
                                 WeightedR2_dCtrl=r2_on_deltas(y - c0, q - c0, w),
                                 Pearson_dCtrl=pearson(q - c0, y - c0),
                                 SignAgree_all=sign_agreement(q - c0, y - c0, 1.0),
                                 SignAgree_top10=sign_agreement(q - c0, y - c0, 0.10)))
            rec = dict(dataset=ds, space=pname, cell_type=t, n_sig=int((pv["gt"] < 0.05).sum()))
            for nmm, fn in (("MSE", lambda z: mse(z, y)), ("MAE", lambda z: mae(z, y)),
                            ("WMSE", lambda z: wmse(z, y, w)), ("WMAE", lambda z: wmae(z, y, w)),
                            ("R2_dCtrl", lambda z: r2_on_deltas(y - c0, z - c0)),
                            ("WeightedR2_dCtrl", lambda z: r2_on_deltas(y - c0, z - c0, w)),
                            ("Pearson_dCtrl", lambda z: pearson(z - c0, y - c0)),
                            ("SignAgree_all", lambda z: sign_agreement(z - c0, y - c0, 1.0)),
                            ("SignAgree_top10", lambda z: sign_agreement(z - c0, y - c0, 0.10))):
                rec[f"DRF_{nmm}"] = drf(fn, y, ypos, yneg, True)
            drows.append(rec)
        print(f"[{ds}/{pname}] done ({len(rows)} rows)", flush=True)
    del XR, XP, P

B = pd.DataFrame(rows);  B.to_csv(f"{D}/external_calibration_gene.csv", index=False)
Dd = pd.DataFrame(drows); Dd.to_csv(f"{D}/external_drf_gene.csv", index=False)
pd.set_option("display.width", 250)
print("\ncell types scored:", Dd.groupby(["dataset","space"]).size().to_dict(), flush=True)
print("\nMEAN DRF by space:")
print(Dd.groupby("space")[[c for c in Dd.columns if c.startswith("DRF_")]].mean().round(3).to_string(), flush=True)
print("\nMEAN SignAgree_all by predictor and space:")
print(B.pivot_table(index="predictor", columns=["space","dataset"], values="SignAgree_all").round(3).to_string(), flush=True)
