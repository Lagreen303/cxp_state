import pandas as pd, numpy as np
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
df=pd.read_csv(f"{D}/drf_by_condition.csv")
d=df[df.negative_control=="N1_dataset_mean"].copy()
bins=[0,1,5,10,25,50,100,200,400,10000]
lab=["0","1-4","5-9","10-24","25-49","50-99","100-199","200-399","400+"]
d["sig_bin"]=pd.cut(d.n_sig, bins=bins, right=False, labels=lab)
mc=[c for c in d.columns if c.startswith("DRF_")]
g=d.groupby(["space","sig_bin"], observed=True)[mc].mean().reset_index()
g["n"]=d.groupby(["space","sig_bin"], observed=True).size().values
g.round(4).to_csv(f"{D}/drf_by_sigbin.csv", index=False)
print("n_sig distribution per space:")
print(d.groupby("space").n_sig.describe()[["25%","50%","75%","max"]].round(1).to_string())
print("\nspearman(n_sig, DRF) per space:")
from scipy.stats import spearmanr
for sp_ in ["regulon","gene"]:
    s=d[d.space==sp_]
    out=[f"{m.replace(chr(68)+chr(82)+chr(70)+chr(95),chr(39)+chr(39)):18s} {spearmanr(s.n_sig, s[m], nan_policy=chr(111)+chr(109)+chr(105)+chr(116))[0]:+.3f}" for m in mc]
    print(" ", sp_, "|", " ".join(out))
