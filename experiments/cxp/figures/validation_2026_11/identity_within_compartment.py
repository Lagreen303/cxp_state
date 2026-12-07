import numpy as np, pandas as pd, json
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
F=np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
regs=[str(x) for x in F["regulons"]]; cts=[str(x) for x in F["cell_types"]]
CM=F["control_mean"]; RUB=json.load(open(f"{D}/_rubric.json"))
ri={g:i for i,g in enumerate(regs)}; ci={t:i for i,t in enumerate(cts)}
COMP={"T/NK":["CD4 Naive","CD4 Memory","Treg","CD8 Naive","CD8 Memory","MAIT","NKT","NK","NK CD56bright","ILC"],
      "Myeloid/DC":["CD14 Mono","CD16 Mono","cDC","pDC"],
      "B/plasma":["B Naive","B Intermediate_Memory","Plasmablast"]}
rows=[]
for comp,members in COMP.items():
    idx=[ci[m] for m in members]
    sub=CM[idx]; Zs=(sub-sub.mean(0))/(sub.std(0)+1e-12)
    for tf,exp in RUB.items():
        if tf not in ri: continue
        ex=[e for e in exp if e in members]
        if not ex: continue
        z=Zs[:,ri[tf]]; order=np.argsort(-z)
        rank={members[j]:r+1 for r,j in enumerate(order)}
        rows.append(dict(compartment=comp, tf=tf, n_types=len(members),
                         expected="; ".join(ex), top=members[order[0]],
                         best_rank=min(rank[e] for e in ex),
                         hit_within=bool(members[order[0]] in ex)))
W=pd.DataFrame(rows); W.to_csv(f"{D}/identity_within_compartment.csv", index=False)
print("WITHIN-COMPARTMENT RE-TEST (z computed only across the cell types of that compartment)")
for comp in COMP:
    s=W[W.compartment==comp]
    print(f"\n{comp}  ({len(COMP[comp])} cell types)  hit {int(s.hit_within.sum())}/{len(s)}")
    print(s[["tf","expected","top","best_rank","hit_within"]].to_string(index=False))
print("\nOVERALL within-compartment:", int(W.hit_within.sum()), "/", len(W))
