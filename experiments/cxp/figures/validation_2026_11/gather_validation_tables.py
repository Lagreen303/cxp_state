#!/usr/bin/env python3
"""Rebuild the tidy per-cell-type tables behind the CxP validation figures.

Reads the scoring outputs written by cxp_pathway_delta_metrics.py /
cxp_sign_concordance.py / cxp_gene_external_validation.py /
cxp_gene_baselines_external.py and emits three tables consumed by
plot_validation_figures.py:

    external_all_per_celltype_v2.csv
    internal_all90_allfeature.csv
    cxp_celltype_winners.csv

NOTE: most source directories live on /scratch, which is not backed up.
Outputs are written to --out-dir (default: alongside this script on ddnb) so
the figures stay regenerable after a scratch purge.
"""
import argparse, glob, os
from pathlib import Path
import numpy as np, pandas as pd

CXP_RUN = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
           "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/pathway_delta_metrics")
SCRATCH = "/scratch/lag1e24"

EXT_CXP = {"kang": f"{SCRATCH}/ext_relabel_v2/kang",
           "gse178429": f"{SCRATCH}/ext_relabel_v2/gse178429",
           "gse205095": f"{SCRATCH}/ext_new/gse205095",
           "gse233917": f"{SCRATCH}/ext_new/gse233917",
           "gse289019": f"{SCRATCH}/ext_new/gse289019"}
BASE = ["cytokine_mean", "additive", "celltype_mean"]
BNAME = {"cytokine_mean": "cytokine mean", "additive": "additive", "celltype_mean": "cell-type mean"}


def external(out):
    rows = []
    for lab, d in EXT_CXP.items():
        M = pd.read_csv(f"{d}/metrics/pathway_delta_metrics_per_celltype.csv").set_index("cell_type")
        S = pd.read_csv(f"{d}/sign/sign_concordance_per_celltype.csv").set_index("cell_type")
        for ct in M.index:
            if ct not in S.index:
                continue
            rows.append(dict(dataset=lab, method="CxP 666 regulons - model", nfeat="666",
                             cell_type=ct, n_ctrl=M.loc[ct].get("n_cells_ctrl", np.nan),
                             pearson=M.loc[ct, "pearson_delta_mean"],
                             spearman=M.loc[ct, "spearman_delta_mean"],
                             sign10=S.loc[ct, "sign_agree_top10pct"],
                             sign_all=S.loc[ct, "sign_agree_top100pct"],
                             real_l2=M.loc[ct].get("real_delta_l2_mean", np.nan)))
    # gene model: kang 2,000 comes from the convention test, the rest from the v2 run
    gm = [("kang", "2,000",
           f"{SCRATCH}/emb3way/kang_lognorm_fullgene/kang_lognorm_fullgene_gene_external_per_celltype.csv")]
    for p in glob.glob(f"{SCRATCH}/gene_model_ext_v2/*_p*/*_per_celltype.csv"):
        lab, panel = os.path.basename(os.path.dirname(p)).rsplit("_", 1)
        gm.append((lab, "top-666" if panel == "p666" else "2,000", p))
    for lab, nf, p in gm:
        if not os.path.exists(p):
            print("MISSING gene model", lab, nf); continue
        for _, r in pd.read_csv(p).iterrows():
            rows.append(dict(dataset=lab, method=f"STATE {nf} genes - model", nfeat=nf,
                             cell_type=r["cell_type"], n_ctrl=r["n_ctrl"], pearson=r["pearson_delta"],
                             spearman=r["spearman_delta"], sign10=r.get("sign_agree_top10.0pct", np.nan),
                             sign_all=r.get("sign_agree_all", np.nan),
                             real_l2=r.get("real_delta_l2", np.nan)))
    for dd in sorted(glob.glob(f"{SCRATCH}/gene_baselines_ext_v2/*_p*")):
        if not os.path.isdir(dd):
            continue
        lab, panel = os.path.basename(dd).rsplit("_", 1)
        nf = "top-666" if panel == "p666" else "2,000"
        f = glob.glob(f"{dd}/*_per_celltype.csv")
        if not f:
            continue
        for _, r in pd.read_csv(f[0]).iterrows():
            if r["baseline"] not in BNAME:
                continue
            rows.append(dict(dataset=lab, method=f"STATE {nf} genes - {BNAME[r['baseline']]}", nfeat=nf,
                             cell_type=r["cell_type"], n_ctrl=r["n_ctrl"], pearson=r["pearson_delta"],
                             spearman=r["spearman_delta"], sign10=r.get("sign_agree_top10.0pct", np.nan),
                             sign_all=r.get("sign_agree_all", np.nan), real_l2=np.nan))
    df = pd.DataFrame(rows)
    df = df[df.cell_type.astype(str) != "Unknown"]
    df.to_csv(out / "external_all_per_celltype_v2.csv", index=False)
    print("external:", df.shape, "methods:", df.method.nunique())
    return df


def internal(out):
    SRC = {"pathway_666|MODEL_CxP": (f"{CXP_RUN}/pathway_delta_metrics_per_celltype.csv",
                                     f"{CXP_RUN}/sign_concordance/sign_concordance_per_celltype.csv"),
           "gene_2000|MODEL_Xstate": (f"{SCRATCH}/xstate_eval_full/run/eval_best.ckpt/metrics/pathway_delta_metrics_per_celltype.csv",
                                      f"{SCRATCH}/xstate_eval_full/run/eval_best.ckpt/sign/sign_concordance_per_celltype.csv"),
           "gene_top666|MODEL_Xstate": (f"{SCRATCH}/top666_full_s30000/score_MODEL/metrics/pathway_delta_metrics_per_celltype.csv",
                                        f"{SCRATCH}/top666_full_s30000/score_MODEL/sign/sign_concordance_per_celltype.csv")}
    for b in BASE:
        SRC[f"gene_2000|{b}"] = (f"{SCRATCH}/base_gene_full/score_{b}/metrics/pathway_delta_metrics_per_celltype.csv",
                                 f"{SCRATCH}/base_gene_full/score_{b}/sign/sign_concordance_per_celltype.csv")
        SRC[f"gene_top666|{b}"] = (f"{SCRATCH}/top666_full_s30000/score_{b}/metrics/pathway_delta_metrics_per_celltype.csv",
                                   f"{SCRATCH}/top666_full_s30000/score_{b}/sign/sign_concordance_per_celltype.csv")
    rows = []
    for k, (mp, sp) in SRC.items():
        if not (os.path.exists(mp) and os.path.exists(sp)):
            print("MISSING internal", k); continue
        M = pd.read_csv(mp).set_index("cell_type")
        S = pd.read_csv(sp).set_index("cell_type")
        for ct in M.index:
            if ct not in S.index:
                continue
            rows.append(dict(key=k, cell_type=ct,
                             pearson_delta=M.loc[ct, "pearson_delta_mean"],
                             spearman_delta=M.loc[ct, "spearman_delta_mean"],
                             sign10=S.loc[ct, "sign_agree_top10pct"],
                             sign_all=S.loc[ct, "sign_agree_top100pct"]))
    df = pd.DataFrame(rows)
    df.to_csv(out / "internal_all90_allfeature.csv", index=False)
    print("internal:", df.shape, "methods:", df.key.nunique())
    return df


def winners(ext, out, min_ctrl=50):
    d = ext[ext.n_ctrl >= min_ctrl]
    rows = []
    for ds, g in d.groupby("dataset"):
        cxp = g[g.method == "CxP 666 regulons - model"].set_index("cell_type")
        other = g[g.method != "CxP 666 regulons - model"]
        best = other.groupby("cell_type").sign10.max()
        obs_gene = g[g.method == "STATE 2,000 genes - model"].set_index("cell_type").real_l2
        for ct in cxp.index:
            if ct not in best.index:
                continue
            rows.append(dict(dataset=ds, cell_type=ct, n_ctrl=int(cxp.loc[ct, "n_ctrl"]),
                             cxp_sign10=cxp.loc[ct, "sign10"], best_other_sign10=best[ct],
                             margin=cxp.loc[ct, "sign10"] - best[ct],
                             cxp_sign_all=cxp.loc[ct, "sign_all"], cxp_pearson=cxp.loc[ct, "pearson"],
                             obs_l2_pathway=cxp.loc[ct, "real_l2"], obs_l2_gene=obs_gene.get(ct, np.nan)))
    R = pd.DataFrame(rows)
    R["obs_rank_pathway"] = R.groupby("dataset").obs_l2_pathway.rank(ascending=False)
    R.to_csv(out / "cxp_celltype_winners.csv", index=False)
    print("winners:", R.shape)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ext = external(out)
    internal(out)
    winners(ext, out)
    print("tables written to", out)


if __name__ == "__main__":
    main()
