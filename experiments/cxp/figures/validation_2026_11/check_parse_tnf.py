
import numpy as np
CXP=("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
     "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
     "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
z=np.load(CXP, allow_pickle=True)
cys=[str(x) for x in z["cytokines"]]; cts=[str(x) for x in z["cell_types"]]
feats=np.array([str(x) for x in z["pathways"]])
real=z["real_delta"]; nc=z["n_cells"]
norms=np.linalg.norm(real, axis=2)           # (ct, cyt)
med=np.median(norms, axis=0)
order=np.argsort(-med)
print("Parse observed ||delta|| per cytokine, median over 18 cell types")
print("  rank  cytokine          ||d||")
for r,i in enumerate(order[:8],1): print(f"  {r:4d}  {cys[i]:16s} {med[i]:6.2f}")
print("   ...")
for t in ["IFN-beta","IFN-gamma","TNF-alpha","IL-11"]:
    i=cys.index(t); rk=int(np.where(order==i)[0][0])+1
    print(f"  {rk:4d}  {t:16s} {med[i]:6.2f}")
print("\nNF-kB core (RELA,NFKB1) observed delta in Parse TNF-alpha, per cell type:")
j=cys.index("TNF-alpha")
ia=[int(np.where(feats==g)[0][0]) for g in ["RELA","NFKB1"]]
for i,ct in enumerate(cts):
    v=real[i,j,:]
    o=np.argsort(-v); rk=np.empty(len(v),int); rk[o]=np.arange(1,len(v)+1)
    print(f"  {ct:22s} RELA {v[ia[0]]:+.3f} (rank {rk[ia[0]]:3d})  NFKB1 {v[ia[1]]:+.3f} (rank {rk[ia[1]]:3d})  ||d|| {np.linalg.norm(v):5.2f}  n={nc[i,j]}")
