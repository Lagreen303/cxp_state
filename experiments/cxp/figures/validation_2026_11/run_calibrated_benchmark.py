#!/usr/bin/env python
"""Re-benchmark CxP and the gene arm under calibrated metrics, internal task.

All training-derived baselines are CONTROL-ANCHORED: prediction = held-out control mean +
(training profile - training control mean). In a cross-context task the raw training mean
carries the training context's own baseline offset, which is a confound their within-dataset
setting does not have. Both anchored and raw N1 are scored so the effect is measurable.

Outputs: calibration_benchmark.csv (per condition x predictor x metric x space)
         drf_anchored.csv (DRF recomputed with the anchored negative control)
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import (mse, mae, wmse, wmae, pearson, r2_on_deltas, deg_weights,
                                      interpolation_alpha, interpolated_duplicate,
                                      sign_agreement, nir, pds, drf)
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
MODEL = {"regulon": ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
                     "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
                     "pathway_delta_metrics/sign_concordance/delta_tensors.npz", "CxP model"),
         "gene":    ("/scratch/lag1e24/xstate_eval_full/run/eval_best.ckpt/sign/delta_tensors.npz",
                     "STATE gene model")}
MIN = 10
rows, drows = [], []
for space in ("regulon", "gene"):
    C = np.load(f"{D}/controls_{space}_internal.npz", allow_pickle=True)
    E = np.load(f"{D}/de_{space}_internal.npz", allow_pickle=True)
    M = np.load(MODEL[space][0], allow_pickle=True); mname = MODEL[space][1]
    cts = [str(x) for x in C["cell_types"]]; cys = [str(x) for x in C["cytokines"]]
    mu_gt, mu_td, n_gt, n_td = C["mu_gt"], C["mu_td"], C["n_gt"], C["n_td"]
    muc, mu_tr, n_tr, muc_tr = C["mu_ctrl_gt"], C["mu_train"], C["n_train"], C["mu_train_ctrl"]
    v = n_tr > 0
    d_tr = mu_tr - muc_tr[:, None, :]                       # training deltas vs training control
    N1_raw = np.nanmean(mu_tr[v], axis=0)                   # raw training mean (what compute_drf used)
    d_N1 = np.nanmean(d_tr[v], axis=0)                      # anchored: mean training delta
    d_N2 = np.nanmean(np.where(v[..., None], d_tr, np.nan), axis=0)   # per cytokine
    d_CT = np.nanmean(np.where(v[..., None], d_tr, np.nan), axis=1)   # per cell type
    g_delta = np.nanmean(d_tr[v], axis=0)
    alpha = interpolation_alpha(E["pvals_td"])
    ok = (n_gt >= MIN) & (n_td >= MIN) & np.isfinite(mu_gt).all(-1) & np.isfinite(mu_td).all(-1)
    print(f"[{space}] {int(ok.sum())} conditions, model {mname}", flush=True)
    keys, Ymat, preds_mat = [], [], {}
    for i in range(len(cts)):
        for j in range(len(cys)):
            if not ok[i, j]: continue
            c0, y = muc[i], mu_gt[i, j]
            w = deg_weights(E["scores_gt"][i, j])
            P = {
              mname:                      c0 + M["pred_delta"][i, j],
              "technical duplicate":      mu_td[i, j],
              "dataset mean (anchored)":  c0 + d_N1,
              "dataset mean (raw)":       N1_raw,
              "cytokine mean":            c0 + d_N2[j],
              "cell-type mean":           c0 + d_CT[i],
              "matched training lookup":  c0 + d_tr[i, j],
              "additive":                 c0 + d_N2[j] + d_CT[i] - g_delta,
              "control baseline":         c0.copy(),
            }
            P["interpolated duplicate"] = interpolated_duplicate(mu_td[i, j], c0 + d_N1, alpha[i, j])
            for nm, p in P.items():
                if not np.isfinite(p).all(): continue
                rows.append(dict(space=space, cell_type=cts[i], cytokine=cys[j], predictor=nm,
                                 n_gt=int(n_gt[i, j]), n_sig=int(np.nansum(E["pvals_gt"][i, j] < 0.05)),
                                 MSE=mse(p, y), MAE=mae(p, y), WMSE=wmse(p, y, w), WMAE=wmae(p, y, w),
                                 Pearson_dCtrl=pearson(p - c0, y - c0),
                                 WeightedR2_dCtrl=r2_on_deltas(y - c0, p - c0, w),
                                 SignAgree_all=sign_agreement(p - c0, y - c0, 1.0),
                                 SignAgree_top10=sign_agreement(p - c0, y - c0, 0.10)))
                preds_mat.setdefault(nm, []).append(p)
            keys.append((i, j)); Ymat.append(y)
            # DRF with the anchored negative control
            yneg = c0 + d_N1; ypos = P["interpolated duplicate"]
            rec = dict(space=space, cell_type=cts[i], cytokine=cys[j],
                       n_sig=int(np.nansum(E["pvals_gt"][i, j] < 0.05)))
            for nmm, fn in (("MSE", lambda z: mse(z, y)), ("WMSE", lambda z: wmse(z, y, w)),
                            ("Pearson_dCtrl", lambda z: pearson(z - c0, y - c0)),
                            ("SignAgree_all", lambda z: sign_agreement(z - c0, y - c0, 1.0)),
                            ("SignAgree_top10", lambda z: sign_agreement(z - c0, y - c0, 0.10))):
                rec[f"DRF_{nmm}"] = drf(fn, y, ypos, yneg, True)
            drows.append(rec)
    Y = np.array(Ymat)
    for nm, lst in preds_mat.items():
        A = np.array(lst)
        if A.shape != Y.shape: continue
        rows.append(dict(space=space, cell_type="__ALL__", cytokine="__ALL__", predictor=nm,
                         n_gt=-1, n_sig=-1, NIR=float(np.nanmean(nir(A, Y))),
                         PDS=float(np.nanmean(pds(A, Y)))))
df = pd.DataFrame(rows); df.to_csv(f"{D}/calibration_benchmark.csv", index=False)
dd = pd.DataFrame(drows); dd.to_csv(f"{D}/drf_anchored.csv", index=False)
pd.set_option("display.width", 250)
per = df[df.cell_type != "__ALL__"].groupby(["space", "predictor"])[
    ["WMSE", "MSE", "Pearson_dCtrl", "SignAgree_all", "SignAgree_top10"]].mean()
print("\nMEAN PERFORMANCE (WMSE/MSE lower better; others higher better)")
print(per.round(4).to_string())
ret = df[df.cell_type == "__ALL__"].set_index(["space", "predictor"])[["NIR", "PDS"]]
print("\nRETRIEVAL\n" + ret.round(3).to_string())
print("\nDRF with ANCHORED negative control (compare to drf_summary.csv raw N1)")
print(dd.groupby("space")[[c for c in dd.columns if c.startswith("DRF_")]].mean().round(3).to_string())
