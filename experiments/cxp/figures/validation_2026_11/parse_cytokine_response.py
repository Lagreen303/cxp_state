
import numpy as np, pandas as pd
CXP=("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
     "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
     "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
z=np.load(CXP, allow_pickle=True)
cys=[str(x) for x in z["cytokines"]]
real=z["real_delta"].astype(np.float64)
norms=np.linalg.norm(np.nan_to_num(real, nan=np.nan), axis=2)
norms=np.where(np.isfinite(norms), norms, np.nan)
med=np.nanmedian(norms, axis=0)
df=pd.DataFrame(dict(cytokine=cys, obs_norm_median=med)).dropna()
df["rank"]=df.obs_norm_median.rank(ascending=False).astype(int)
df=df.sort_values("rank")
df.to_csv("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/parse_cytokine_response.csv", index=False)
print("n cytokines", len(df))
print(df.head(3).to_string(index=False))
print(df[df.cytokine.isin(["IFN-beta","IFN-gamma","TNF-alpha","IL-11"])].to_string(index=False))
