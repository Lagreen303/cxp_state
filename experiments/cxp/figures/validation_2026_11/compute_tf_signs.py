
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
rows=[]
MIN=50
for ds,(cy,rub,p) in EXT.items():
    ar,_,af,acts,anc,anl = load(CXP,cy)
    er,ep,ef,ects,enc,enl = load(p,cy)
    ek=[i for i,ct in enumerate(ects) if min(int(enc[i]),int(enl[i]))>=MIN]
    ak=[k for k,ct in enumerate(acts) if min(int(anc[k]),int(anl[k]))>=MIN]
    pair=[(i,acts.index(ects[i])) for i in ek if ects[i] in acts and
          min(int(anc[acts.index(ects[i])]),int(anl[acts.index(ects[i])]))>=MIN]
    tfs=CORE[rub]+[t for t in CONTEXT[rub] if t not in CORE[rub]]
    for g in tfs:
        h=np.where(ef==g)[0]
        if not len(h): continue
        h=h[0]
        rows.append(dict(dataset=ds,cytokine=cy,rubric=rub,tf=g,
            role="core" if g in CORE[rub] else "context",
            atlas_frac_up=float((ar[ak,h]>0).mean()),
            ext_obs_frac_up=float((er[ek,h]>0).mean()),
            ext_pred_frac_up=float((ep[ek,h]>0).mean()),
            sign_agree_pred_obs=float(np.mean([np.sign(ep[i,h])==np.sign(er[i,h]) for i,_ in pair])),
            sign_agree_atlas_obs=float(np.mean([np.sign(ar[k,h])==np.sign(er[i,h]) for i,k in pair])),
            n_cell_types=len(ek), n_paired=len(pair)))
df=pd.DataFrame(rows)
df.to_csv("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11/figure3_tf_signs.csv", index=False)
print(df.groupby("dataset")[["atlas_frac_up","ext_obs_frac_up","ext_pred_frac_up","sign_agree_pred_obs"]].mean().round(3).to_string())
print("rows", df.shape)
