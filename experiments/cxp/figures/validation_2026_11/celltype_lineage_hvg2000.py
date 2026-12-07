#!/usr/bin/env python
"""Cell-type lineage structure in GENE space (the gene arm's own 2,000-HVG panel),
as a matched comparator to the 666-regulon analysis.

Same cells as the TF-activity version: PBS cytokine, train2 donors.
.X of parse_atlas_state_hvg2000.h5ad is already normalize_total(1e4)+log1p.
Cell-type labels are harmonised to the CxP convention (slash -> underscore).

Outputs: celltype_profile_correlation_hvg2000.csv, gene_specificity_hvg2000.csv,
         celltype_mean_hvg2000.npz
"""
import h5py, numpy as np, pandas as pd, scipy.sparse as sp
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

P = "/iridisfs/ddnb/Luke/cellxpathway/outputs/v2/shared/parse_atlas_state_hvg2000.h5ad"
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
TRAIN2 = {"Donor1","Donor2","Donor3","Donor4","Donor5","Donor6","Donor10","Donor11","Donor12"}
BLOCK = 400_000

with h5py.File(P, "r") as f:
    vk = f["var"].attrs.get("_index", "_index")
    genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["var"][vk][:]])
    def cat(name):
        g = f["obs"][name]
        cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
        return cats[g["codes"][:]]
    ct = np.char.replace(cat("cell_type").astype(str), "/", "_")
    cy, dn = cat("cytokine"), cat("donor")
    keep = (cy == "PBS") & np.isin(dn, list(TRAIN2))
    cell_types = np.array(sorted(set(ct[keep].tolist())))
    ti = {t: i for i, t in enumerate(cell_types)}
    print(f"PBS train2 cells {int(keep.sum())} | cell types {len(cell_types)} | genes {len(genes)}", flush=True)
    sums = np.zeros((len(cell_types), len(genes)), dtype=np.float64)
    cnts = np.zeros(len(cell_types), dtype=np.int64)
    X = f["X"]; Xip, Xi, Xd = X["indptr"], X["indices"], X["data"]
    n = len(ct)
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        sel = np.where(keep[s:e])[0]
        if sel.size == 0: continue
        p0, p1 = int(Xip[s]), int(Xip[e])
        blk = sp.csr_matrix((Xd[p0:p1], Xi[p0:p1], Xip[s:e+1] - p0),
                            shape=(e - s, len(genes)))[sel]
        g = np.array([ti[x] for x in ct[s:e][sel]])
        G = sp.csr_matrix((np.ones(len(g)), (g, np.arange(len(g)))),
                          shape=(len(cell_types), len(g)))
        sums += np.asarray((G @ blk).todense())
        np.add.at(cnts, g, 1)
        print(f"  {e}/{n}", flush=True)

CM = sums / np.maximum(cnts, 1)[:, None]
np.savez_compressed(f"{D}/celltype_mean_hvg2000.npz", cell_types=cell_types,
                    genes=genes, mean_expr=CM, n_cells=cnts)
keepg = CM.std(0) > 1e-9
print(f"genes with non-zero between-cell-type variance: {int(keepg.sum())}/{len(genes)}", flush=True)
CMk, gk = CM[:, keepg], genes[keepg]
Z = (CMk - CMk.mean(0)) / (CMk.std(0) + 1e-12)
mn, mx = CMk.min(0), CMk.max(0)
tau = (1 - (CMk - mn) / np.maximum(mx - mn, 1e-12)).sum(0) / (len(cell_types) - 1)
S = pd.DataFrame({"gene": gk, "tau": tau, "max_z": Z.max(0),
                  "argmax_cell_type": [cell_types[i] for i in Z.argmax(0)]})
S.to_csv(f"{D}/gene_specificity_hvg2000.csv", index=False)
C = np.corrcoef(CMk)
pd.DataFrame(C, index=cell_types, columns=cell_types).to_csv(
    f"{D}/celltype_profile_correlation_hvg2000.csv")
L = linkage(squareform(np.clip(1 - C, 0, None), checks=False), method="average")
for k in (2, 3, 4):
    lab = fcluster(L, k, criterion="maxclust")
    print(f"\nCLUSTERS k={k}")
    for cl in sorted(set(lab)):
        print("   ", cl, sorted([cell_types[i] for i in range(len(cell_types)) if lab[i] == cl]))
vc = S.argmax_cell_type.value_counts().reindex(cell_types).fillna(0).astype(int)
print("\nGENES PEAKING PER CELL TYPE (uniform expectation %.1f)" % (keepg.sum() / len(cell_types)))
print("  " + "  ".join(f"{t}:{v}" for t, v in vc.items()))
print(f"\ntau median {np.median(tau):.3f} | max_z median {np.median(Z.max(0)):.2f}")
