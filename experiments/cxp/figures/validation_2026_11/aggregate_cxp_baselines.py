
import pandas as pd
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
df=pd.read_csv(f"{D}/cxp_baselines_per_celltype.csv")
mc=["sign_agree_top1pct","sign_agree_top10pct","sign_agree_top100pct","pearson_delta","spearman_delta","mae","rmse"]
g=df.groupby(["dataset","method","cell_type"], as_index=False).agg(
    **{m:(m,"mean") for m in mc}, n_ctrl=("n_ctrl","first"), n_cyto=("cytokine","nunique"))
g.round(5).to_csv(f"{D}/cxp_baselines_percelltype_agg.csv", index=False)
print("rows", len(g), "datasets", g.dataset.nunique(), "methods", g.method.nunique())
