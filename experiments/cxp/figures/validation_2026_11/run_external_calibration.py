#!/usr/bin/env python
"""Calibration framework on the five external datasets, regulon space.

Limits, stated up front and enforced in code:
  * one cytokine per dataset -> vs-rest DE is impossible, DE is vs CONTROL. This reintroduces
    exactly the control bias the vs-rest convention exists to avoid, so external DRF is NOT
    pooled with internal DRF.
  * NIR and PDS rank a prediction against other conditions' ground truths; with one cytokine
    the ranking is over cell types only, which is a different quantity. OMITTED.
  * gene space is not covered here: the gene-arm external predictions come from a separate
    chain and are not in these paired files.
Baselines are training deltas (from cxp_baseline_fits.npz) anchored to each external
dataset's own control mean.
Outputs: external_calibration.csv, external_drf.csv
D6 FIXED 2026-12-08: the model is now control-anchored like every baseline.
Metric parity with the internal table: MAE, WMAE, R2_dCtrl and WeightedR2_dCtrl
are now carried into external_drf.csv. NIR and PDS remain structurally
impossible externally (one cytokine per dataset) -- see the note above.
"""
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp, scanpy as sc, sys
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import (mse, mae, wmse, wmae, pearson, r2_on_deltas, deg_weights,
                                      interpolation_alpha, interpolated_duplicate,
                                      sign_agreement, drf)
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
SETS = {"Kang GSE96583": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang", "IFN-beta"),
        "GSE178429":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429", "IFN-gamma"),
        "GSE205095":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095", "TNF-alpha"),
        "GSE289019":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019", "TNF-alpha"),
        "GSE233917":     ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917", "IL-11")}
SEED, MIN_CTRL, MIN_HALF = 20261202, 50, 10
F = np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
regs = [str(x) for x in F["regulons"]]; fcts = [str(x) for x in F["cell_types"]]
fcys = [str(x) for x in F["cytokines"]]
d_match, d_cyto, d_ct = F["matched_lookup"], F["cytokine_mean"], F["celltype_mean"]
d_add, d_glob = F["additive"], F["global_mean"]
rows, drows = [], []
for ds, (path, cyto) in SETS.items():
    R = ad.read_h5ad(f"{path}/adata_real.h5ad"); P = ad.read_h5ad(f"{path}/adata_pred.h5ad")
    assert list(R.var_names) == regs, f"{ds}: regulon order differs"
    lab = R.obs["cytokine"].astype(str).to_numpy()
    ct = np.asarray(R.obs["cell_type"].astype(str).to_numpy(), dtype="U64")
    ct = np.char.replace(ct, "/", "_")   # np.char needs a real <U dtype, not object
    XR = np.asarray(R.X.todense()) if sp.issparse(R.X) else np.asarray(R.X)
    XP = np.asarray(P.X.todense()) if sp.issparse(P.X) else np.asarray(P.X)
    rng = np.random.default_rng(SEED)
    if cyto not in fcys:
        print(f"[{ds}] cytokine {cyto} not in training vocabulary -- skipped", flush=True); continue
    jc = fcys.index(cyto)
    for t in sorted(set(ct.tolist())):
        if t not in fcts: continue
        it = fcts.index(t)
        ci = np.where((ct == t) & (lab == "control"))[0]
        ti = np.where((ct == t) & (lab == cyto))[0]
        if len(ci) < MIN_CTRL or len(ti) < 2 * MIN_HALF: continue
        perm = rng.permutation(len(ti)); gt_i, td_i = ti[perm[len(ti)//2:]], ti[perm[:len(ti)//2]]
        if min(len(gt_i), len(td_i)) < MIN_HALF: continue
        c0 = XR[ci].mean(0); y = XR[gt_i].mean(0); mtd = XR[td_i].mean(0)
        # DE vs control, separately per half (single cytokine -> no "rest" available)
        pv, scr = {}, {}
        for tag, idx in (("gt", gt_i), ("td", td_i)):
            A = ad.AnnData(np.vstack([XR[idx], XR[ci]]),
                           obs=pd.DataFrame({"g": ["p"]*len(idx) + ["c"]*len(ci)}),
                           var=pd.DataFrame(index=regs))
            A.obs["g"] = A.obs["g"].astype("category")
            sc.tl.rank_genes_groups(A, "g", groups=["p"], reference="c", method="wilcoxon")
            r_ = A.uns["rank_genes_groups"]; nm = np.asarray(r_["names"]["p"])
            order = np.array([regs.index(g) for g in nm])
            p_ = np.empty(len(regs)); s_ = np.empty(len(regs))
            p_[order] = np.asarray(r_["pvals_adj"]["p"]); s_[order] = np.asarray(r_["scores"]["p"])
            pv[tag], scr[tag] = p_, s_
        w = deg_weights(scr["gt"]); alpha = interpolation_alpha(pv["td"])
        yneg = c0 + d_cyto[jc]                      # cytokine mean, anchored (N2)
        ypos = interpolated_duplicate(mtd, yneg, alpha)
        # D6 FIX (2026-12-08): the model was entered as its RAW absolute predicted
        # profile while every baseline is c0 + delta. p - c0 then carried the model's
        # control-bias vector b = XP[ci].mean(0) - c0, whose norm is 1.0-4.2x the
        # observed delta. Anchor it the same way: c0 + (pred_treated - pred_control).
        p_model = c0 + (XP[gt_i].mean(0) - XP[ci].mean(0))
        PRED = {"CxP model": p_model, "technical duplicate": mtd,
                "interpolated duplicate": ypos, "cytokine mean": yneg,
                "matched training lookup": c0 + d_match[it, jc],
                "cell-type mean": c0 + d_ct[it],
                "additive": c0 + d_add[it, jc], "control baseline": c0.copy()}
        for nm_, p_ in PRED.items():
            rows.append(dict(dataset=ds, cytokine=cyto, cell_type=t, predictor=nm_,
                             n_ctrl=len(ci), n_gt=len(gt_i), n_td=len(td_i),
                             n_sig=int((pv["gt"] < 0.05).sum()),
                             MSE=mse(p_, y), MAE=mae(p_, y),
                             WMSE=wmse(p_, y, w), WMAE=wmae(p_, y, w),
                             R2_dCtrl=r2_on_deltas(y - c0, p_ - c0),
                             WeightedR2_dCtrl=r2_on_deltas(y - c0, p_ - c0, w),
                             Pearson_dCtrl=pearson(p_ - c0, y - c0),
                             SignAgree_all=sign_agreement(p_ - c0, y - c0, 1.0),
                             SignAgree_top10=sign_agreement(p_ - c0, y - c0, 0.10)))
        rec = dict(dataset=ds, cell_type=t, n_sig=int((pv["gt"] < 0.05).sum()))
        for nmm, fn in (("MSE", lambda z: mse(z, y)), ("MAE", lambda z: mae(z, y)),
                        ("WMSE", lambda z: wmse(z, y, w)), ("WMAE", lambda z: wmae(z, y, w)),
                        ("R2_dCtrl", lambda z: r2_on_deltas(y - c0, z - c0)),
                        ("WeightedR2_dCtrl", lambda z: r2_on_deltas(y - c0, z - c0, w)),
                        ("Pearson_dCtrl", lambda z: pearson(z - c0, y - c0)),
                        ("SignAgree_all", lambda z: sign_agreement(z - c0, y - c0, 1.0)),
                        ("SignAgree_top10", lambda z: sign_agreement(z - c0, y - c0, 0.10))):
            rec[f"DRF_{nmm}"] = drf(fn, y, ypos, yneg, True)
        drows.append(rec)
    print(f"[{ds}] done", flush=True); del R, P, XR, XP
B = pd.DataFrame(rows); B.to_csv(f"{D}/external_calibration.csv", index=False)
Dd = pd.DataFrame(drows); Dd.to_csv(f"{D}/external_drf.csv", index=False)
pd.set_option("display.width", 240)
print("\nn cell types scored per dataset:", Dd.groupby("dataset").size().to_dict())
print("\nsignificant regulons per condition (vs control):")
print(Dd.groupby("dataset").n_sig.describe()[["50%","max"]].round(0).to_string())
print("\nMEAN DRF, EXTERNAL (vs-control DE -- not comparable to internal)")
print(Dd.groupby("dataset")[[c for c in Dd.columns if c.startswith("DRF_")]].mean().round(3).to_string())
print("\nMEAN WMSE by predictor (lower better)")
print(B.pivot_table(index="predictor", columns="dataset", values="WMSE").round(4).to_string())
print("\nMEAN SignAgree_all by predictor")
print(B.pivot_table(index="predictor", columns="dataset", values="SignAgree_all").round(4).to_string())
