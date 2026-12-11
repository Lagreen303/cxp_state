#!/usr/bin/env python
"""Score CxP pathway-space simple baselines against observed deltas.

Baselines are fitted on internal TRAINING donors only (cxp_baseline_fits.npz);
this script only consumes them. Metric definitions replicate
experiments/cxp/cxp_sign_concordance.py exactly:
  sign_agree_topKpct : top kk = max(4, round(K*666)) features by DESCENDING |observed delta|,
                       agreement = mean(np.sign(obs) == np.sign(pred)) over that set.
  f = 1.00 gives the all-feature column.
pearson/spearman are over all 666 features. mae/rmse are added so that the
no-change baseline (a constant zero vector, for which sign and correlation are
structurally undefined) has a defensible metric.
"""
import numpy as np, pandas as pd, json
from scipy.stats import pearsonr, spearmanr

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
FITS = f"{D}/cxp_baseline_fits.npz"
RUN = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
SETS = {
    "internal_ALL90": (RUN, None,   None),
    "Kang GSE96583":  ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang/sign/delta_tensors.npz",      "IFN-beta",  50),
    "GSE178429":      ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429/sign/delta_tensors.npz", "IFN-gamma", 50),
    "GSE205095":      ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095/sign/delta_tensors.npz",        "TNF-alpha", 50),
    "GSE289019":      ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019/sign/delta_tensors.npz",        "TNF-alpha", 50),
    "GSE233917":      ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917/sign/delta_tensors.npz",        "IL-11",     50),
}
FRACS = [0.01, 0.10, 1.00]

F = np.load(FITS, allow_pickle=True)
fit_ct = [str(x) for x in F["cell_types"]]
fit_cy = [str(x) for x in F["cytokines"]]
fit_rg = [str(x) for x in F["regulons"]]
TI = {t: i for i, t in enumerate(fit_ct)}
CI = {y: i for i, y in enumerate(fit_cy)}

def metrics(obs, pred):
    rec = {}
    order = np.argsort(-np.abs(obs))
    for f in FRACS:
        kk = max(4, int(round(f * len(obs))))
        sel = order[:kk]
        rec[f"sign_agree_top{int(f*100)}pct"] = float((np.sign(obs[sel]) == np.sign(pred[sel])).mean())
    const = np.allclose(pred, pred[0])
    rec["pearson_delta"] = np.nan if const else float(pearsonr(pred, obs)[0])
    rec["spearman_delta"] = np.nan if const else float(spearmanr(pred, obs)[0])
    rec["mae"] = float(np.mean(np.abs(pred - obs)))
    rec["rmse"] = float(np.sqrt(np.mean((pred - obs) ** 2)))
    return rec

rows = []
for ds, (path, cyto_fixed, min_ctrl) in SETS.items():
    z = np.load(path, allow_pickle=True)
    cts = [str(x) for x in z["cell_types"]]
    cys = [str(x) for x in z["cytokines"]]
    rgs = [str(x) for x in z["pathways"]]
    assert rgs == fit_rg, f"{ds}: regulon order differs from fits"
    DR, DP = z["real_delta"], z["pred_delta"]
    nctrl = z["n_ctrl"]
    for i, ct in enumerate(cts):
        if ct not in TI:
            continue                       # drops 'Unknown'
        if min_ctrl is not None and int(nctrl[i]) < min_ctrl:
            continue
        for j, cy in enumerate(cys):
            key = cyto_fixed if cyto_fixed is not None else cy
            if key not in CI:
                continue
            obs = DR[i, j]
            if not np.isfinite(obs).all():
                continue
            ti, ci = TI[ct], CI[key]
            preds = {
                "CxP model":              DP[i, j],
                "matched training lookup": F["matched_lookup"][ti, ci],
                "cytokine mean":           F["cytokine_mean"][ci],
                "cell-type mean":          F["celltype_mean"][ti],
                "additive":                F["additive"][ti, ci],
                "no change":               np.zeros(len(obs)),
            }
            for name, pr in preds.items():
                rec = dict(dataset=ds, cell_type=ct, cytokine=key, method=name,
                           n_ctrl=int(nctrl[i]), n_pert=int(z["n_cells"][i, j]))
                rec.update(metrics(obs, np.asarray(pr, dtype=float)))
                rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv(f"{D}/cxp_baselines_per_celltype.csv", index=False)

mcols = [c for c in df.columns if c.startswith("sign_agree") or c in
         ("pearson_delta", "spearman_delta", "mae", "rmse")]
# ESTABLISHED CONVENTION: mean over cytokines within a cell type, then median
# over cell types. Verified to reproduce the saved internal ALL90 figures
# (all-feature sign 0.6268, top-10% 0.7682, pearson 0.3547, spearman 0.3405).
per_ct = df.groupby(["dataset", "method", "cell_type"])[mcols].mean().reset_index()
summ = per_ct.groupby(["dataset", "method"])[mcols].median().reset_index()
summ["n_cell_types"] = per_ct.groupby(["dataset", "method"]).size().values
summ.to_csv(f"{D}/cxp_baselines_summary.csv", index=False)

chk = summ[(summ.dataset == "internal_ALL90") & (summ.method == "CxP model")].iloc[0]
print(json.dumps({
    "rows": len(df), "datasets": int(df.dataset.nunique()),
    "internal_cxp_model_sign_all": round(float(chk["sign_agree_top100pct"]), 4),
    "internal_cxp_model_pearson": round(float(chk["pearson_delta"]), 4),
    "internal_cxp_model_spearman": round(float(chk["spearman_delta"]), 4),
    "internal_cxp_mean_sign_all": round(float(
        df[(df.dataset == "internal_ALL90") & (df.method == "CxP model")]["sign_agree_top100pct"].mean()), 4),
    "cell_types_per_dataset": {k: int(v) for k, v in
        per_ct[per_ct.method == "CxP model"].groupby("dataset").size().items()},
}, indent=1))
