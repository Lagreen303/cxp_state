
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
MIN=50; rows=[]
for ds,(cy,rub,p) in EXT.items():
    ar,_,af,acts,anc,anl=load(CXP,cy)
    er,ep,ef,ects,enc,enl=load(p,cy)
    tfs=CORE[rub]+[t for t in CONTEXT[rub] if t not in CORE[rub]]
    for i,ct in enumerate(ects):
        if min(int(enc[i]),int(enl[i]))<MIN: continue
        k=acts.index(ct) if ct in acts else None
        if k is None or min(int(anc[k]),int(anl[k]))<MIN: continue
        for g in tfs:
            h=np.where(ef==g)[0]
            if not len(h): continue
            h=h[0]
            rows.append(dict(dataset=ds,cytokine=cy,rubric=rub,cell_type=ct,tf=g,
                role="core" if g in CORE[rub] else "context",
                atlas=float(ar[k,h]), ext_obs=float(er[i,h]), pred=float(ep[i,h]),
                n_ext_ctrl=int(enc[i]), n_atlas_ctrl=int(anc[k])))
df=pd.DataFrame(rows)
df.to_csv("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/figure3_percelltype_signs.csv", index=False)
print(df.groupby("dataset").cell_type.nunique().to_string()); print("rows", df.shape)
