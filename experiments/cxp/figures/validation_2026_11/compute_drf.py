#!/usr/bin/env python
"""DRF (dynamic range fraction) per metric, per feature space, internal task.

positive control y_p = interpolated duplicate = alpha*mu_td + (1-alpha)*mu_neg
                       alpha = 1 - p_adj from the TECHNICAL-DUPLICATE half only
negative control y_n = N1 dataset mean (primary) or N2 cytokine mean (sensitivity)
ground truth    y    = mu_gt   (scores perfectly by construction)
weights              = from the GROUND-TRUTH half DE scores (no leak into y_p)

Outputs: drf_by_metric.csv (per condition), drf_summary.csv (mean DRF per metric x space x
negative control), computed only on conditions with >=10 cells in both halves.
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import (mse, mae, wmse, wmae, pearson, r2_on_deltas,
                                      deg_weights, interpolation_alpha, interpolated_duplicate,
                                      sign_agreement, nir, pds, drf)

D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
MIN_CELLS = 10
rows, matrows = [], []

for space in ("regulon", "gene"):
    C = np.load(f"{D}/controls_{space}_internal.npz", allow_pickle=True)
    E = np.load(f"{D}/de_{space}_internal.npz", allow_pickle=True)
    cts = [str(x) for x in C["cell_types"]]; cys = [str(x) for x in C["cytokines"]]
    mu_gt, mu_td = C["mu_gt"], C["mu_td"]
    n_gt, n_td = C["n_gt"], C["n_td"]
    muc = C["mu_ctrl_gt"]                      # (nT, F) held-out PBS mean, GT half
    mu_train, n_train = C["mu_train"], C["n_train"]
    # --- negative controls, built from TRAINING data only ---
    valid_tr = n_train > 0
    N1 = np.nanmean(mu_train[valid_tr], axis=0)                      # dataset mean, eq. 2
    N2 = np.nanmean(np.where(valid_tr[..., None], mu_train, np.nan), axis=0)  # per cytokine
    ok = (n_gt >= MIN_CELLS) & (n_td >= MIN_CELLS) & np.isfinite(mu_gt).all(-1) & np.isfinite(mu_td).all(-1)
    print(f"[{space}] scoring {int(ok.sum())} conditions", flush=True)
    alpha_all = interpolation_alpha(E["pvals_td"])
    W_all = np.stack([[deg_weights(E["scores_gt"][i, j]) for j in range(len(cys))]
                      for i in range(len(cts))])
    store = {}
    for negname, NEG in (("N1_dataset_mean", None), ("N2_cytokine_mean", None)):
        pass
    for negname in ("N1_dataset_mean", "N2_cytokine_mean"):
        Y, P, Nn = [], [], []
        for i in range(len(cts)):
            for j in range(len(cys)):
                if not ok[i, j]: continue
                yneg = N1 if negname == "N1_dataset_mean" else N2[j]
                if not np.isfinite(yneg).all(): continue
                ypos = interpolated_duplicate(mu_td[i, j], yneg, alpha_all[i, j])
                y = mu_gt[i, j]; w = W_all[i, j]
                c = muc[i]
                dy, dp, dn_ = y - c, ypos - c, yneg - c
                M = {
                 "MSE":            (lambda v: mse(v, y), False),
                 "MAE":            (lambda v: mae(v, y), False),
                 "WMSE":           (lambda v: wmse(v, y, w), False),
                 "WMAE":           (lambda v: wmae(v, y, w), False),
                 "Pearson_dCtrl":  (lambda v: pearson(v - c, dy), True),
                 "R2_dCtrl":       (lambda v: r2_on_deltas(dy, v - c), True),
                 "WeightedR2_dCtrl":(lambda v: r2_on_deltas(dy, v - c, w), True),
                 "SignAgree_all":  (lambda v: sign_agreement(v - c, dy, 1.0), True),
                 "SignAgree_top10":(lambda v: sign_agreement(v - c, dy, 0.10), True),
                }
                rec = dict(space=space, negative_control=negname,
                           cell_type=cts[i], cytokine=cys[j],
                           n_gt=int(n_gt[i, j]), n_td=int(n_td[i, j]),
                           n_sig=int(np.nansum(E["pvals_gt"][i, j] < 0.05)))
                for name, (fn, hib) in M.items():
                    rec[f"DRF_{name}"] = drf(fn, y, ypos, yneg, hib)
                    rec[f"pos_{name}"] = fn(ypos); rec[f"neg_{name}"] = fn(yneg)
                rows.append(rec)
                Y.append(y); P.append(ypos); Nn.append(yneg)
        # retrieval metrics are matrix-level
        Y, P, Nn = np.array(Y), np.array(P), np.array(Nn)
        for fname, fn in (("NIR", nir), ("PDS", pds)):
            v_pos, v_neg = np.nanmean(fn(P, Y)), np.nanmean(fn(Nn, Y))
            v_true = 1.0
            matrows.append(dict(space=space, negative_control=negname, metric=fname,
                                pos=float(v_pos), neg=float(v_neg),
                                DRF=float((v_pos - v_neg) / (v_true - v_neg + 1e-8))))
        print(f"  [{space}/{negname}] n={len(Y)}  NIR pos {matrows[-2]['pos']:.3f} "
              f"neg {matrows[-2]['neg']:.3f}", flush=True)

df = pd.DataFrame(rows); df.to_csv(f"{D}/drf_by_condition.csv", index=False)
mat = pd.DataFrame(matrows); mat.to_csv(f"{D}/drf_retrieval.csv", index=False)
dcols = [c for c in df.columns if c.startswith("DRF_")]
summ = df.groupby(["space", "negative_control"])[dcols].mean().reset_index()
summ.to_csv(f"{D}/drf_summary.csv", index=False)
pd.set_option("display.width", 250)
print("\nMEAN DRF (higher = metric can see the positive control)")
print(summ.round(3).to_string(index=False))
print("\nretrieval metrics")
print(mat.round(3).to_string(index=False))
