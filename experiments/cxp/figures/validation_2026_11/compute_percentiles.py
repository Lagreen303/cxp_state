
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
def pct(vec, idx):
    v=np.asarray(vec,dtype=float); ok=np.isfinite(v)
    return float((v[ok] < v[idx]).mean()*100.0)
MIN=50; rows=[]; dist=[]
for ds,(cy,rub,p) in EXT.items():
    ar,_,af,acts,anc,anl=load(CXP,cy); er,ep,ef,ects,enc,enl=load(p,cy)
    tfs=CORE[rub]+[t for t in CONTEXT[rub] if t not in CORE[rub]]
    for i,ct in enumerate(ects):
        if min(int(enc[i]),int(enl[i]))<MIN: continue
        if ct not in acts: continue
        k=acts.index(ct)
        if min(int(anc[k]),int(anl[k]))<MIN: continue
        for src,vec in (("atlas",ar[k]),("ext_obs",er[i]),("pred",ep[i])):
            v=np.asarray(vec,float)
            dist.append(dict(dataset=ds,cell_type=ct,source=src,
                             sd=float(np.nanstd(v)), iqr=float(np.nanpercentile(v,75)-np.nanpercentile(v,25)),
                             p99=float(np.nanpercentile(np.abs(v),99)), med_abs=float(np.nanmedian(np.abs(v))),
                             top_over_med=float(np.nanpercentile(np.abs(v),99)/(np.nanmedian(np.abs(v))+1e-12))))
        for g in tfs:
            h=np.where(ef==g)[0]
            if not len(h): continue
            h=h[0]
            rows.append(dict(dataset=ds,cytokine=cy,rubric=rub,cell_type=ct,tf=g,
                role="core" if g in CORE[rub] else "context",
                atlas_pct=pct(ar[k],h), ext_obs_pct=pct(er[i],h), pred_pct=pct(ep[i],h),
                atlas=float(ar[k,h]), ext_obs=float(er[i,h]), pred=float(ep[i,h])))
R=pd.DataFrame(rows); Dd=pd.DataFrame(dist).drop_duplicates()
B="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
R.to_csv(f"{B}/figure3_percentiles.csv",index=False); Dd.to_csv(f"{B}/figure3_score_spread.csv",index=False)
print(R.groupby("dataset")[["atlas_pct","ext_obs_pct","pred_pct"]].median().round(1).to_string())
print(); print(Dd.groupby(["dataset","source"]).med_abs.median().round(4).to_string())
print("rows",R.shape,Dd.shape)
