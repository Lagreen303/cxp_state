
import numpy as np, pandas as pd, json
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
from scipy.stats import mannwhitneyu
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
F=np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
regs=[str(x) for x in F["regulons"]]; cts=[str(x) for x in F["cell_types"]]
CM=F["control_mean"]; nT,nF=CM.shape
Z=(CM-CM.mean(0))/(CM.std(0)+1e-12)
# Tau specificity per regulon (min-max within regulon across cell types)
mn=CM.min(0); mx=CM.max(0); rng=np.maximum(mx-mn,1e-12)
X=(CM-mn)/rng
tau=(1-X).sum(0)/(nT-1)
S=pd.DataFrame({"regulon":regs,"tau":tau,"max_z":Z.max(0),
                "argmax_cell_type":[cts[i] for i in Z.argmax(0)]})
S.to_csv(f"{D}/regulon_specificity.csv", index=False)
# permutation null for max_z: shuffle cell-type labels within each regulon
rng_=np.random.default_rng(0)
null=np.array([np.sort(rng_.permuted(Z,axis=0),axis=0)[-1] for _ in range(200)]).ravel()
print("(1) DATA-DRIVEN SPECIFICITY ACROSS 666 REGULONS")
print(f"  tau: median {np.median(tau):.3f}  IQR {np.percentile(tau,25):.3f}-{np.percentile(tau,75):.3f}")
print(f"  max_z: median {np.median(Z.max(0)):.2f}  p90 {np.percentile(Z.max(0),90):.2f}  max {Z.max():.2f}")
for thr in (2,3):
    print(f"  regulons with max_z > {thr}: {int((Z.max(0)>thr).sum())} ({100*(Z.max(0)>thr).mean():.1f}%)"
          f"   null expectation {100*(null>thr).mean():.1f}%")
print("\n(2) REGULONS FOR WHICH EACH CELL TYPE IS THE PEAK")
vc=S.argmax_cell_type.value_counts().reindex(cts).fillna(0).astype(int)
print("  " + "  ".join(f"{t}:{v}" for t,v in vc.items()))
print(f"  expected if uniform: {nF/nT:.1f} per cell type  |  chi2-style max/min {vc.max()}/{vc.min()}")
# (3) lineage structure
C=np.corrcoef(CM)
Cd=pd.DataFrame(C, index=cts, columns=cts); Cd.to_csv(f"{D}/celltype_profile_correlation.csv")
L=linkage(squareform(np.clip(1-C,0,None), checks=False), method="average")
for k in (2,3,4):
    lab=fcluster(L,k,criterion="maxclust")
    print(f"\n(3) HIERARCHICAL CLUSTERS k={k}")
    for cl in sorted(set(lab)):
        print("   ", cl, sorted([cts[i] for i in range(nT) if lab[i]==cl]))
# (4) canonical vs data-driven
RUB=json.load(open(f"{D}/_rubric.json"))
S["canonical"]=S.regulon.isin(RUB)
u,p=mannwhitneyu(S[S.canonical].tau, S[~S.canonical].tau, alternative="greater")
print(f"\n(4) CANONICAL LINEAGE TFs vs THE REST")
print(f"  tau  canonical {S[S.canonical].tau.median():.3f}  other {S[~S.canonical].tau.median():.3f}  p={p:.4f}  (n={int(S.canonical.sum())})")
u2,p2=mannwhitneyu(S[S.canonical].max_z, S[~S.canonical].max_z, alternative="greater")
print(f"  max_z canonical {S[S.canonical].max_z.median():.2f}   other {S[~S.canonical].max_z.median():.2f}   p={p2:.4f}")
