#!/usr/bin/env python
"""DRF for ALL metrics against the CONTROL-ANCHORED negative control, internal task.

Supersedes compute_drf.py, which used the raw training mean. In a cross-context task the raw
mean carries the training context's baseline offset, which makes the negative control
artificially bad and inflates DRF (measured: its WMSE is 3.8x worse than anchored and its
retrieval score is exactly chance). Everything here uses
    y_neg = held-out control mean + mean training delta        (N1, anchored)
    y_neg = held-out control mean + training delta of that cytokine  (N2, anchored)
Output: drf_summary_anchored.csv, drf_retrieval_anchored.csv
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import (mse, mae, wmse, wmae, pearson, r2_on_deltas, deg_weights,
                                      interpolation_alpha, interpolated_duplicate,
                                      sign_agreement, nir, pds, drf)
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
MIN = 10
rows, matrows = [], []
for space in ("regulon", "gene"):
    C = np.load(f"{D}/controls_{space}_internal.npz", allow_pickle=True)
    E = np.load(f"{D}/de_{space}_internal.npz", allow_pickle=True)
    cts = [str(x) for x in C["cell_types"]]; cys = [str(x) for x in C["cytokines"]]
    mu_gt, mu_td, n_gt, n_td = C["mu_gt"], C["mu_td"], C["n_gt"], C["n_td"]
    muc, mu_tr, n_tr, muc_tr = C["mu_ctrl_gt"], C["mu_train"], C["n_train"], C["mu_train_ctrl"]
    v = n_tr > 0
    d_tr = mu_tr - muc_tr[:, None, :]
    d_N1 = np.nanmean(d_tr[v], axis=0)
    d_N2 = np.nanmean(np.where(v[..., None], d_tr, np.nan), axis=0)
    alpha = interpolation_alpha(E["pvals_td"])
    ok = (n_gt >= MIN) & (n_td >= MIN) & np.isfinite(mu_gt).all(-1) & np.isfinite(mu_td).all(-1)
    print(f"[{space}] {int(ok.sum())} conditions", flush=True)
    for negname in ("N1_dataset_mean_anchored", "N2_cytokine_mean_anchored"):
        Y, Pp, Nn = [], [], []
        for i in range(len(cts)):
            for j in range(len(cys)):
                if not ok[i, j]: continue
                c0 = muc[i]; y = mu_gt[i, j]; w = deg_weights(E["scores_gt"][i, j])
                yneg = c0 + (d_N1 if negname.startswith("N1") else d_N2[j])
                if not np.isfinite(yneg).all(): continue
                ypos = interpolated_duplicate(mu_td[i, j], yneg, alpha[i, j])
                M = {"MSE": lambda z: mse(z, y), "MAE": lambda z: mae(z, y),
                     "WMSE": lambda z: wmse(z, y, w), "WMAE": lambda z: wmae(z, y, w),
                     "Pearson_dCtrl": lambda z: pearson(z - c0, y - c0),
                     "R2_dCtrl": lambda z: r2_on_deltas(y - c0, z - c0),
                     "WeightedR2_dCtrl": lambda z: r2_on_deltas(y - c0, z - c0, w),
                     "SignAgree_all": lambda z: sign_agreement(z - c0, y - c0, 1.0),
                     "SignAgree_top10": lambda z: sign_agreement(z - c0, y - c0, 0.10)}
                rec = dict(space=space, negative_control=negname, cell_type=cts[i],
                           cytokine=cys[j], n_sig=int(np.nansum(E["pvals_gt"][i, j] < 0.05)))
                for nm, fn in M.items():
                    rec[f"DRF_{nm}"] = drf(fn, y, ypos, yneg, True)
                rows.append(rec); Y.append(y); Pp.append(ypos); Nn.append(yneg)
        Y, Pp, Nn = np.array(Y), np.array(Pp), np.array(Nn)
        for fname, fn in (("NIR", nir), ("PDS", pds)):
            vp, vn = float(np.nanmean(fn(Pp, Y))), float(np.nanmean(fn(Nn, Y)))
            matrows.append(dict(space=space, negative_control=negname, metric=fname,
                                pos=vp, neg=vn, DRF=(vp - vn) / (1.0 - vn + 1e-8)))
        print(f"  [{space}/{negname}] n={len(Y)}", flush=True)
df = pd.DataFrame(rows)
dcols = [c for c in df.columns if c.startswith("DRF_")]
summ = df.groupby(["space", "negative_control"])[dcols].mean().reset_index()
summ.to_csv(f"{D}/drf_summary_anchored.csv", index=False)
mat = pd.DataFrame(matrows); mat.to_csv(f"{D}/drf_retrieval_anchored.csv", index=False)
pd.set_option("display.width", 260)
print("\nMEAN DRF, ANCHORED NEGATIVE CONTROL")
print(summ.round(3).to_string(index=False))
print("\nRETRIEVAL, ANCHORED")
print(mat.round(3).to_string(index=False))
