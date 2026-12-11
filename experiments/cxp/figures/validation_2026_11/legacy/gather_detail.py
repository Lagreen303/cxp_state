
import os, glob, numpy as np, pandas as pd
rows=[]
CXP={"kang":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang","gse178429":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429",
     "gse205095":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095","gse233917":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917",
     "gse289019":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019"}
for lab,d in CXP.items():
    M=pd.read_csv(f"{d}/metrics/pathway_delta_metrics_per_celltype.csv").set_index("cell_type")
    S=pd.read_csv(f"{d}/sign/sign_concordance_per_celltype.csv").set_index("cell_type")
    for ct in M.index:
        if ct not in S.index: continue
        rows.append(dict(dataset=lab, method="CxP", cell_type=ct, n_ctrl=M.loc[ct].get("n_cells_ctrl",np.nan),
            sign10=S.loc[ct,"sign_agree_top10pct"], sign_all=S.loc[ct,"sign_agree_top100pct"],
            pearson=M.loc[ct,"pearson_delta_mean"],
            real_l2=M.loc[ct].get("real_delta_l2_mean",np.nan),
            pred_l2=M.loc[ct].get("pred_delta_l2_mean",np.nan)))
def add(lab, nf, path, meth):
    if not os.path.exists(path): return
    for _,r in pd.read_csv(path).iterrows():
        rows.append(dict(dataset=lab, method=f"{meth}|{nf}", cell_type=r["cell_type"], n_ctrl=r["n_ctrl"],
            sign10=r.get("sign_agree_top10.0pct",np.nan), sign_all=r.get("sign_agree_all",np.nan),
            pearson=r["pearson_delta"], real_l2=r.get("real_delta_l2",np.nan),
            pred_l2=r.get("pred_delta_l2",np.nan)))
add("kang","2000","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/meta/embeddings_2026_12/emb3way/kang_lognorm_fullgene/kang_lognorm_fullgene_gene_external_per_celltype.csv","gene_model")
for p in glob.glob("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/gene/gene_model_ext_v2/*_p*/*_per_celltype.csv"):
    b=os.path.basename(os.path.dirname(p)); lab,panel=b.rsplit("_",1)
    add(lab, "666" if panel=="p666" else "2000", p, "gene_model")
NAME={"cytokine_mean":"cytokine_mean","additive":"additive","celltype_mean":"celltype_mean"}
for dd in sorted(glob.glob("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/gene/gene_baselines_ext_v2/*_p*")):
    if not os.path.isdir(dd): continue
    b=os.path.basename(dd); lab,panel=b.rsplit("_",1); nf="666" if panel=="p666" else "2000"
    f=glob.glob(f"{dd}/*_per_celltype.csv")
    if not f: continue
    for _,r in pd.read_csv(f[0]).iterrows():
        if r["baseline"] not in NAME: continue
        rows.append(dict(dataset=lab, method=f"{NAME[r['baseline']]}|{nf}", cell_type=r["cell_type"],
            n_ctrl=r["n_ctrl"], sign10=r.get("sign_agree_top10.0pct",np.nan),
            sign_all=r.get("sign_agree_all",np.nan), pearson=r["pearson_delta"],
            real_l2=r.get("real_delta_l2",np.nan), pred_l2=r.get("pred_delta_l2",np.nan)))
df=pd.DataFrame(rows); df=df[df.cell_type.astype(str)!="Unknown"]
df.to_csv("/scratch/lag1e24/external_celltype_detail.csv", index=False)
print("cols with real_l2 non-null by method family:")
df["fam"]=df.method.str.split("|").str[0]
print(df.groupby("fam").real_l2.apply(lambda s: s.notna().mean()).round(3).to_string())
print("\nrows", len(df))
