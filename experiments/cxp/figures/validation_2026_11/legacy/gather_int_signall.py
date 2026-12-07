
import pandas as pd, os
SRC={
 "pathway_666|MODEL_CxP":"/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/pathway_delta_metrics/sign_concordance/sign_concordance_per_celltype.csv",
 "gene_2000|MODEL_Xstate":"/scratch/lag1e24/xstate_eval_full/run/eval_best.ckpt/sign/sign_concordance_per_celltype.csv",
 "gene_top666|MODEL_Xstate":"/scratch/lag1e24/top666_full_s30000/score_MODEL/sign/sign_concordance_per_celltype.csv",
}
for b in ["cytokine_mean","additive","celltype_mean"]:
    SRC[f"gene_2000|{b}"]=f"/scratch/lag1e24/base_gene_full/score_{b}/sign/sign_concordance_per_celltype.csv"
    SRC[f"gene_top666|{b}"]=f"/scratch/lag1e24/top666_full_s30000/score_{b}/sign/sign_concordance_per_celltype.csv"
rows=[]
for k,p in SRC.items():
    if not os.path.exists(p): print("MISSING",k,p); continue
    t=pd.read_csv(p)
    if "sign_agree_top100pct" not in t.columns:
        print("NO top100pct",k,list(t.columns)[:6]); continue
    for _,r in t.iterrows():
        rows.append(dict(key=k, cell_type=r["cell_type"], sign_all=r["sign_agree_top100pct"],
                         sign10=r.get("sign_agree_top10pct"), n_ctrl=r.get("n_cells_ctrl")))
df=pd.DataFrame(rows)
df.to_csv("/scratch/lag1e24/internal_sign_all.csv", index=False)
print(df.groupby("key").agg(n=("cell_type","size"), med_all=("sign_all","median"), med10=("sign10","median")).round(4).to_string())
