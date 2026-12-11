
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
CORE={"type1":["STAT1","STAT2","IRF9"],"type2":["STAT1","IRF1"],"tnf":["RELA","NFKB1"],"il11":["STAT3"]}
CONTEXT={"type1":["IRF1","IRF7"],"type2":["STAT2","IRF9","IRF7"],
         "tnf":["REL","RELB","NFKB2"],"il11":["STAT1","NFKB1"]}
SETS={"Kang GSE96583":("IFN-beta","type1","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang"),
      "GSE178429":("IFN-gamma","type2","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429"),
      "GSE205095":("TNF-alpha","tnf","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095"),
      "GSE289019":("TNF-alpha","tnf","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019"),
      "GSE233917":("IL-11","il11","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917")}
def dense(A, rows):
    X=A[rows].X
    return np.asarray(X.todense()) if sp.issparse(X) else np.asarray(X)
out=[]
for ds,(cy,rub,d) in SETS.items():
    R=ad.read_h5ad(f"{d}/adata_real.h5ad"); P=ad.read_h5ad(f"{d}/adata_pred.h5ad")
    assert list(R.var_names)==list(P.var_names)
    lab=R.obs["cytokine"].astype(str).to_numpy(); ct=R.obs["cell_type"].astype(str).to_numpy() if "cell_type" in R.obs else None
    ctrl=np.where(lab=="control")[0]; stim=np.where(lab==cy)[0]
    prof={"control_observed":dense(R,ctrl).mean(0),
          "treated_observed":dense(R,stim).mean(0),
          "treated_predicted":dense(P,stim).mean(0)}
    tfs=set(CORE[rub])|set(CONTEXT[rub])
    for k,v in prof.items():
        for r,g in enumerate(R.var_names):
            out.append(dict(dataset=ds,cytokine=cy,panel=k,regulon=str(g),score=round(float(v[r]),5),
                            canonical=("core" if g in CORE[rub] else ("context" if g in CONTEXT[rub] else "")),
                            n_cells=len(ctrl) if k.startswith("control") else len(stim)))
    del R,P
df=pd.DataFrame(out)
df.to_csv("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/figure_regulon_absolute.csv.gz",
          index=False, compression="gzip")
print(df.groupby(["dataset","panel"]).score.agg(n="count",
      iqr=lambda s: float(np.percentile(s,75)-np.percentile(s,25)), med="median").round(4).to_string())
