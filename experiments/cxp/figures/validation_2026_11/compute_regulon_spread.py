
import numpy as np, pandas as pd
CORE={"type1":["STAT1","STAT2","IRF9"],"type2":["STAT1","IRF1"],"tnf":["RELA","NFKB1"],"il11":["STAT3"]}
CONTEXT={"type1":["IRF1","IRF7"],"type2":["STAT2","IRF9","IRF7"],
         "tnf":["REL","RELB","NFKB2"],"il11":["STAT1","NFKB1"]}
CXP=("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
     "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
     "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
EXT={"Kang GSE96583":("IFN-beta","type1","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang/sign/delta_tensors.npz"),
     "GSE178429":("IFN-gamma","type2","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429/sign/delta_tensors.npz"),
     "GSE205095":("TNF-alpha","tnf","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095/sign/delta_tensors.npz"),
     "GSE289019":("TNF-alpha","tnf","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019/sign/delta_tensors.npz"),
     "GSE233917":("IL-11","il11","/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917/sign/delta_tensors.npz")}
def load(p,cy):
    z=np.load(p,allow_pickle=True); f=np.array([str(x) for x in z["pathways"]])
    cts=[str(x) for x in z["cell_types"]]; cys=[str(x) for x in z["cytokines"]]; j=cys.index(cy)
    return (z["real_delta"][:,j,:].astype(float), z["pred_delta"][:,j,:].astype(float), f, cts,
            np.asarray(z["n_ctrl"]), np.asarray(z["n_cells"])[:,j])
MIN=50; out=[]
for ds,(cy,rub,p) in EXT.items():
    ar,_,af,acts,anc,anl=load(CXP,cy); er,ep,ef,ects,enc,enl=load(p,cy)
    ek=[i for i,ct in enumerate(ects) if min(int(enc[i]),int(enl[i]))>=MIN and ct in acts
        and min(int(anc[acts.index(ects[i])]),int(anl[acts.index(ects[i])]))>=MIN]
    ak=[acts.index(ects[i]) for i in ek]
    tfs=set(CORE[rub])|set(CONTEXT[rub])
    for src,M,idx in (("atlas",ar,ak),("external",er,ek),("predicted",ep,ek)):
        med=np.nanmedian(M[idx],axis=0)
        for r,g in enumerate(ef):
            out.append(dict(dataset=ds,cytokine=cy,source=src,regulon=str(g),
                            delta=round(float(med[r]),5),
                            canonical=("core" if g in CORE[rub] else ("context" if g in CONTEXT[rub] else "")),
                            n_cell_types=len(idx)))
df=pd.DataFrame(out)
df.to_csv("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/figure_regulon_spread.csv.gz",
          index=False, compression="gzip")
print(df.groupby(["dataset","source"]).delta.agg(["count","std",
      lambda s: float(np.nanpercentile(np.abs(s),99))]).round(4).to_string())
