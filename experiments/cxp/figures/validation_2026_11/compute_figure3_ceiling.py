#!/usr/bin/env python3
"""Transfer-ceiling and named-TF tables for Figure 3.

ceiling: for each external dataset x cell type, sign agreement over CollecTRI
regulons between
    atlas_vs_real  Parse observed delta for that cytokine  vs external observed
    pred_vs_real   CxP prediction                          vs external observed
    atlas_vs_pred  Parse observed                          vs CxP prediction
computed over all 666 regulons and over the top 10% by |external observed delta|.
atlas_vs_real is the ceiling: a model trained on the atlas cannot exceed the
agreement the atlas itself has with the external response.

named_tfs: median signed delta of each canonical TF, per dataset x which.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

CORE = {"type1": ["STAT1", "STAT2", "IRF9"], "type2": ["STAT1", "IRF1"],
        "tnf": ["RELA", "NFKB1"], "il11": ["STAT3"]}
CONTEXT = {"type1": ["IRF1", "IRF7"], "type2": ["STAT2", "IRF9", "IRF7"],
           "tnf": ["REL", "RELB", "NFKB2"], "il11": ["STAT1", "NFKB1"]}
CXP = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
EXT = {"Kang GSE96583": ("IFN-beta", "type1", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang/sign/delta_tensors.npz"),
       "GSE178429": ("IFN-gamma", "type2", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429/sign/delta_tensors.npz"),
       "GSE205095": ("TNF-alpha", "tnf", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095/sign/delta_tensors.npz"),
       "GSE289019": ("TNF-alpha", "tnf", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019/sign/delta_tensors.npz"),
       "GSE233917": ("IL-11", "il11", "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917/sign/delta_tensors.npz")}


def load(npz, cytokine):
    z = np.load(npz, allow_pickle=True)
    feats = np.array([str(x) for x in z["pathways"]])
    cts = [str(x) for x in z["cell_types"]]
    cys = [str(x) for x in z["cytokines"]]
    j = cys.index(cytokine)
    return (z["real_delta"][:, j, :].astype(np.float64),
            z["pred_delta"][:, j, :].astype(np.float64),
            feats, cts, np.asarray(z["n_ctrl"]), np.asarray(z["n_cells"])[:, j])


def agree(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    ok = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    return float((np.sign(a[ok]) == np.sign(b[ok])).mean()) if ok.sum() else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--min-cells", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out_dir)

    rows, tfrows = [], []
    for ds, (cyt, rub, npz) in EXT.items():
        ar, _, afeat, acts, anc, anl = load(CXP, cyt)          # atlas observed
        er, ep, efeat, ects, enc, enl = load(npz, cyt)         # external obs + pred
        assert list(afeat) == list(efeat), "feature order differs"
        for i, ct in enumerate(ects):
            if min(int(enc[i]), int(enl[i])) < a.min_cells or ct not in acts:
                continue
            k = acts.index(ct)
            if min(int(anc[k]), int(anl[k])) < a.min_cells:
                continue
            atlas, real, pred = ar[k], er[i], ep[i]
            top = np.abs(real) >= np.quantile(np.abs(real), 0.90)
            rows.append(dict(dataset=ds, cytokine=cyt, cell_type=ct,
                             n_ext_ctrl=int(enc[i]), n_atlas_ctrl=int(anc[k]),
                             atlas_vs_real=agree(atlas, real), pred_vs_real=agree(pred, real),
                             atlas_vs_pred=agree(atlas, pred),
                             atlas_vs_real_top10=agree(atlas, real, top),
                             pred_vs_real_top10=agree(pred, real, top),
                             atlas_vs_pred_top10=agree(atlas, pred, top)))
        # named TFs: external observed / predicted, and the atlas row once
        tfs = CORE[rub] + [t for t in CONTEXT[rub] if t not in CORE[rub]]
        keep = [i for i, ct in enumerate(ects)
                if min(int(enc[i]), int(enl[i])) >= a.min_cells]
        akeep = [k for k, ct in enumerate(acts)
                 if min(int(anc[k]), int(anl[k])) >= a.min_cells]
        for g in tfs:
            h = np.where(efeat == g)[0]
            if not len(h):
                continue
            tfrows.append(dict(dataset=ds, cytokine=cyt, rubric=rub, tf=g,
                               role="core" if g in CORE[rub] else "context",
                               which="observed", median_delta=float(np.median(er[keep, h[0]])),
                               frac_up=float((er[keep, h[0]] > 0).mean())))
            tfrows.append(dict(dataset=ds, cytokine=cyt, rubric=rub, tf=g,
                               role="core" if g in CORE[rub] else "context",
                               which="predicted", median_delta=float(np.median(ep[keep, h[0]])),
                               frac_up=float((ep[keep, h[0]] > 0).mean())))
            tfrows.append(dict(dataset="Parse atlas", cytokine=cyt, rubric=rub, tf=g,
                               role="core" if g in CORE[rub] else "context",
                               which="observed", median_delta=float(np.median(ar[akeep, h[0]])),
                               frac_up=float((ar[akeep, h[0]] > 0).mean())))
    C = pd.DataFrame(rows).drop_duplicates()
    T = pd.DataFrame(tfrows).drop_duplicates(subset=["dataset", "cytokine", "tf", "which"])
    C.to_csv(out / "figure3_ceiling.csv", index=False)
    T.to_csv(out / "figure3_named_tfs.csv", index=False)
    print(C.groupby("dataset")[["atlas_vs_real", "pred_vs_real", "atlas_vs_pred"]].median().round(3).to_string())
    print("\nceiling rows:", C.shape, "| named-TF rows:", T.shape)


if __name__ == "__main__":
    main()
