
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
        rows.append(dict(dataset=lab, method="CxP 666 regulons - model", nfeat="666", cell_type=ct,
            n_ctrl=M.loc[ct].get("n_cells_ctrl",np.nan), pearson=M.loc[ct,"pearson_delta_mean"],
            spearman=M.loc[ct,"spearman_delta_mean"], sign10=S.loc[ct,"sign_agree_top10pct"],
            sign_all=S.loc[ct,"sign_agree_top100pct"]))
NAME={"cytokine_mean":"cytokine mean","additive":"additive","celltype_mean":"cell-type mean"}
for d in sorted(glob.glob("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/gene/gene_baselines_ext_v2/*_p*")):
    if not os.path.isdir(d): continue
    base=os.path.basename(d); lab,panel=base.rsplit("_",1)
    nf="2,000" if panel=="p2000" else "top-666"
    f=glob.glob(f"{d}/*_per_celltype.csv")
    if not f: continue
    for _,r in pd.read_csv(f[0]).iterrows():
        if r["baseline"] not in NAME: continue
        rows.append(dict(dataset=lab, method=f"STATE {nf} genes - {NAME[r['baseline']]}", nfeat=nf,
            cell_type=r["cell_type"], n_ctrl=r["n_ctrl"], pearson=r["pearson_delta"],
            spearman=r["spearman_delta"], sign10=r.get("sign_agree_top10.0pct",np.nan),
            sign_all=r.get("sign_agree_all",np.nan)))
GM=[("kang","2,000","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/meta/embeddings_2026_12/emb3way/kang_lognorm_fullgene/kang_lognorm_fullgene_gene_external_per_celltype.csv")]
for p in glob.glob("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/gene/gene_model_ext_v2/*_p*/*_per_celltype.csv"):
    base=os.path.basename(os.path.dirname(p)); lab,panel=base.rsplit("_",1)
    GM.append((lab, "2,000" if panel=="p2000" else "top-666", p))
for lab,nf,p in GM:
    if not os.path.exists(p): print("MISSING", lab, nf); continue
    for _,r in pd.read_csv(p).iterrows():
        rows.append(dict(dataset=lab, method=f"STATE {nf} genes - model", nfeat=nf, cell_type=r["cell_type"],
            n_ctrl=r["n_ctrl"], pearson=r["pearson_delta"], spearman=r["spearman_delta"],
            sign10=r.get("sign_agree_top10.0pct",np.nan), sign_all=r.get("sign_agree_all",np.nan)))
df=pd.DataFrame(rows); df=df[df.cell_type.astype(str)!="Unknown"]
df.to_csv("/scratch/lag1e24/external_all_per_celltype_v2.csv", index=False)
print(df.groupby(["dataset","method"]).size().unstack(fill_value=0).to_string())
print("\nkang top-666 model present:", ((df.dataset=="kang")&(df.method=="STATE top-666 genes - model")).sum())
print("sign_all nulls:", df.sign_all.isna().sum(), "of", len(df))
