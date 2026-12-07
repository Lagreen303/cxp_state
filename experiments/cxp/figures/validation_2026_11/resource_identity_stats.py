import h5py, numpy as np, pandas as pd, json
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
P=pd.read_csv(f"{D}/collectri_666_provenance.csv")
F=np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
regs=[str(x) for x in F["regulons"]]; kept=set(regs)
P["in666"]=P.regulon.isin(kept)
k=P[P.in666]; d=P[~P.in666]
st={"collectri_regulons":int(len(P)),"collectri_interactions":int(P.n_members.sum()),
    "scored_666":int(len(k)),"dropped":int(len(d)),
    "interactions_in_666":int(k.n_members.sum()),
    "interactions_dropped":int(d.n_members.sum()),
    "frac_interactions_retained":round(float(k.n_members.sum()/P.n_members.sum()),4),
    "kept_size_median":float(k.n_members.median()),"kept_size_min":int(k.n_members.min()),
    "kept_size_max":int(k.n_members.max()),
    "dropped_size_median":float(d.n_members.median()),
    "dropped_frac_le3":round(float((d.n_members<=3).mean()),4),
    "dropped_frac_le5":round(float((d.n_members<=5).mean()),4),
    "kept_coverage_median":round(float(k.coverage.median()),4),
    "kept_coverage_min":round(float(k.coverage.min()),4),
    "universe_genes":18542}
json.dump(st, open(f"{D}/collectri_666_summary.json","w"), indent=1)
print(json.dumps(st, indent=1))
RUB=json.load(open(f"{D}/_rubric.json"))
cts=[str(x) for x in F["cell_types"]]; CM=F["control_mean"]
Z=(CM-CM.mean(0))/(CM.std(0)+1e-12)
ri={g:i for i,g in enumerate(regs)}
sz=dict(zip(P.regulon,P.n_members))
long=[]; hit=[]
for tf,exp in RUB.items():
    if tf not in ri: continue
    z=Z[:,ri[tf]]; order=np.argsort(-z)
    rank={cts[j]:r+1 for r,j in enumerate(order)}
    ex=[e for e in exp if e in rank]
    hit.append(dict(tf=tf, n_members=int(sz[tf]), expected="; ".join(ex),
                    top_cell_type=cts[order[0]], best_expected_rank=min(rank[e] for e in ex),
                    hit_top1=bool(cts[order[0]] in ex), hit_top3=bool(min(rank[e] for e in ex)<=3)))
    for i,ct in enumerate(cts):
        long.append(dict(tf=tf, cell_type=ct, z=round(float(z[i]),4),
                         expected=bool(ct in ex), n_members=int(sz[tf])))
pd.DataFrame(long).to_csv(f"{D}/celltype_identity_z.csv", index=False)
H=pd.DataFrame(hit); H.to_csv(f"{D}/celltype_identity_tfs.csv", index=False)
print("\nhit_top1", int(H.hit_top1.sum()), "/", len(H), "| hit_top3", int(H.hit_top3.sum()), "/", len(H))
print("median regulon size  HIT", float(H[H.hit_top1].n_members.median()),
      " MISS", float(H[~H.hit_top1].n_members.median()))
from scipy.stats import mannwhitneyu
u,pv=mannwhitneyu(H[H.hit_top1].n_members, H[~H.hit_top1].n_members, alternative="greater")
print(f"size HIT>MISS Mann-Whitney p = {pv:.4f}")
top=[]
for i,ct in enumerate(cts):
    o=np.argsort(-Z[i])[:6]
    top.append(dict(cell_type=ct, median_size_top6=float(np.median([sz[regs[j]] for j in o])),
                    top6=", ".join(f"{regs[j]}({sz[regs[j]]})" for j in o)))
T=pd.DataFrame(top); T.to_csv(f"{D}/celltype_identity_top.csv", index=False)
print("\nmedian regulon size of the top-6 most cell-type-specific:", float(T.median_size_top6.median()),
      "vs all-666 median", float(k.n_members.median()))
