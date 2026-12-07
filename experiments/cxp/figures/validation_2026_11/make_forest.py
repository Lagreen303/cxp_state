import pandas as pd, numpy as np
from scipy import stats
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
df=pd.read_csv(f"{D}/calibration_benchmark.csv")
df=df[df.cell_type!="__ALL__"]
REF="dataset mean (anchored)"
mets=["WMSE","MSE","Pearson_dCtrl","SignAgree_all","SignAgree_top10"]
rows=[]
for space in df.space.unique():
    s=df[df.space==space]
    ref=s[s.predictor==REF].set_index(["cell_type","cytokine"])
    for p in s.predictor.unique():
        if p==REF: continue
        a=s[s.predictor==p].set_index(["cell_type","cytokine"])
        idx=a.index.intersection(ref.index)
        for m in mets:
            d=(a.loc[idx,m]-ref.loc[idx,m]).dropna()
            if len(d)<10: continue
            t,pv=stats.ttest_rel(a.loc[d.index,m], ref.loc[d.index,m])
            se=d.std(ddof=1)/np.sqrt(len(d))
            rows.append(dict(space=space, predictor=p, metric=m, n=len(d),
                             delta=d.mean(), lo=d.mean()-1.96*se, hi=d.mean()+1.96*se,
                             t=t, p_raw=pv))
F=pd.DataFrame(rows)
F["p_bonf"]=np.minimum(F.p_raw*len(F), 1.0)
F.to_csv(f"{D}/calibration_forest.csv", index=False)
print("rows", len(F))
print(F[F.metric=="WMSE"].sort_values(["space","delta"])[["space","predictor","delta","lo","hi","p_bonf"]].round(5).to_string(index=False))
