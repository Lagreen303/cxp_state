import numpy as np, pandas as pd, h5py, json
from scipy.stats import mannwhitneyu, spearmanr
D="/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
CXPW="/iridisfs/ddnb/Luke/cellxpathway"
F=np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
regs=[str(x) for x in F["regulons"]]; cts=[str(x) for x in F["cell_types"]]
CM=F["control_mean"]; Z=(CM-CM.mean(0))/(CM.std(0)+1e-12)
# (a) FLATNESS: how far is each cell type from the cross-cell-type average profile?
flat=pd.DataFrame({"cell_type":cts, "mean_abs_z":np.abs(Z).mean(1),
                   "max_z":Z.max(1), "n_pbs":F["n_ctrl"]})
flat=flat.sort_values("mean_abs_z", ascending=False)
print("(a) PROFILE DISTINCTIVENESS PER CELL TYPE")
print(flat.round(3).to_string(index=False))
rho,p=spearmanr(flat.mean_abs_z, flat.n_pbs)
print(f"  distinctiveness vs PBS cell count: rho {rho:+.3f} p {p:.4f}")
# link to rubric hits
H=pd.read_csv(f"{D}/celltype_identity_tfs.csv")
RUB=json.load(open(f"{D}/_rubric.json"))
dz=dict(zip(flat.cell_type, flat.mean_abs_z))
H["expected_distinctiveness"]=[np.mean([dz[e] for e in RUB[t] if e in dz]) for t in H.tf]
u,pv=mannwhitneyu(H[H.hit_top1].expected_distinctiveness, H[~H.hit_top1].expected_distinctiveness,
                  alternative="greater")
print(f"\n  rubric HIT expected-cell-type distinctiveness {H[H.hit_top1].expected_distinctiveness.median():.3f}"
      f" vs MISS {H[~H.hit_top1].expected_distinctiveness.median():.3f}  Mann-Whitney p={pv:.4f}")
# (b) does the per-gene std down-weight lineage-informative targets?
fs=np.load(f"{CXPW}/outputs/shared/frozen_scaling/collectri_e2_pre_lite_u2_v1.npz", allow_pickle=True)
gmean, gstd = fs["gene_mean"], fs["gene_std"]
uni=[l.split(chr(9))[0] for l in open(f"{CXPW}/resources/canonical_genes.parse10m.protein_coding.tsv").read().split(chr(10)) if l.strip()]
print("\n(b) per-gene scaler: universe", len(uni), "gene_std len", len(gstd),
      "| frac zero-std", round(float((gstd==0).mean()),4))
gidx={g:i for i,g in enumerate(uni[:len(gstd)])}
with h5py.File(f"{CXPW}/resources/collectri.h5","r") as f:
    pids=[x.decode() if isinstance(x,bytes) else str(x) for x in f["pathway_ids"][:]]
    gids=[x.decode() if isinstance(x,bytes) else str(x) for x in f["gene_ids"][:]]
    indptr=f["membership/indptr"][:]; indices=f["membership/indices"][:]
pos={t:i for i,t in enumerate(pids)}
rows=[]
for _,r in H.iterrows():
    if r.tf not in pos: continue
    i=pos[r.tf]; mem=[gids[j] for j in indices[indptr[i]:indptr[i+1]]]
    sv=[gstd[gidx[g]] for g in mem if g in gidx and gstd[gidx[g]]>0]
    if sv: rows.append(dict(tf=r.tf, hit=bool(r.hit_top1), n=len(sv), median_gene_std=float(np.median(sv))))
G=pd.DataFrame(rows)
u2,p2=mannwhitneyu(G[~G.hit].median_gene_std, G[G.hit].median_gene_std, alternative="greater")
print(f"  median target gene_std:  HIT {G[G.hit].median_gene_std.median():.4f}"
      f"  MISS {G[~G.hit].median_gene_std.median():.4f}  (MISS>HIT p={p2:.4f}, n={len(G)})")
flat.to_csv(f"{D}/celltype_profile_distinctiveness.csv", index=False)
G.to_csv(f"{D}/rubric_target_gene_std.csv", index=False)
