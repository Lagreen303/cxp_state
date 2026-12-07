#!/usr/bin/env python
"""Resource justification for the 666 CollecTRI regulons.

(1) Reproduces the 666 filter from first principles: CollecTRI membership x the
    Parse protein-coding canonical gene universe, retained at min_member_coverage 0.5.
(2) Asks whether each cell type's canonical lineage TF regulons are high in the CxP
    representation, using the PBS control mean profile per cell type.
Outputs: collectri_666_provenance.csv, collectri_666_summary.json,
         celltype_identity_tfs.csv, celltype_identity_top.csv
"""
import h5py, numpy as np, pandas as pd, json

CXPW = "/iridisfs/ddnb/Luke/cellxpathway"
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
MIN_COV = 0.5

universe = set(pd.read_csv(f"{CXPW}/resources/canonical_genes.parse10m.protein_coding.tsv",
                          sep="\t", header=None)[0].astype(str))
rows = []
with h5py.File(f"{CXPW}/resources/collectri.h5", "r") as f:
    pids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["pathway_ids"][:]]
    gids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_ids"][:]]
    indptr = f["membership/indptr"][:]
    indices = f["membership/indices"][:]
    shape = tuple(f["membership/shape"][:])
    assert shape[0] == len(pids) and shape[1] == len(gids), (shape, len(pids), len(gids))
    assert len(indptr) == len(pids) + 1, (len(indptr), len(pids))
    in_uni = np.array([g in universe for g in gids])
    for i, t in enumerate(pids):
        sl = indices[indptr[i]:indptr[i + 1]]
        n = len(sl); pres = int(in_uni[sl].sum())
        rows.append((t, n, pres, pres / n if n else 0.0))
P = pd.DataFrame(rows, columns=["regulon", "n_members", "n_in_universe", "coverage"])
P["retained"] = P.coverage >= MIN_COV
P.sort_values("coverage", ascending=False).to_csv(f"{D}/collectri_666_provenance.csv", index=False)

F = np.load(f"{D}/cxp_baseline_fits.npz", allow_pickle=True)
kept666 = [str(x) for x in F["regulons"]]
summ = {
    "collectri_regulons_total": int(len(P)),
    "min_member_coverage": MIN_COV,
    "universe_genes": int(len(universe)),
    "retained_at_threshold": int(P.retained.sum()),
    "scored_regulons_in_model": len(kept666),
    "reproduces_666": bool(sorted(P.loc[P.retained, "regulon"]) == sorted(kept666)),
    "median_regulon_size_all": float(P.n_members.median()),
    "median_regulon_size_retained": float(P.loc[P.retained, "n_members"].median()),
    "median_coverage_all": round(float(P.coverage.median()), 4),
    "median_coverage_retained": round(float(P.loc[P.retained, "coverage"].median()), 4),
    "total_interactions_all": int(P.n_members.sum()),
    "total_interactions_retained": int(P.loc[P.retained, "n_members"].sum()),
}
json.dump(summ, open(f"{D}/collectri_666_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1), flush=True)

# ---- (2) cell-type identity TFs in the CxP control representation ----------
RUBRIC = {
 "SPI1": ["CD14 Mono","CD16 Mono","cDC","pDC"], "CEBPA": ["CD14 Mono","CD16 Mono"],
 "CEBPB": ["CD14 Mono","CD16 Mono"], "CEBPD": ["CD14 Mono","CD16 Mono"],
 "IRF8": ["cDC","pDC","CD16 Mono"], "TCF4": ["pDC"], "BATF3": ["cDC"],
 "PAX5": ["B Naive","B Intermediate_Memory"], "EBF1": ["B Naive","B Intermediate_Memory"],
 "POU2AF1": ["B Naive","B Intermediate_Memory"], "TCF3": ["B Naive","B Intermediate_Memory"],
 "PRDM1": ["Plasmablast"], "XBP1": ["Plasmablast"], "IRF4": ["Plasmablast"],
 "TCF7": ["CD4 Naive","CD8 Naive"], "LEF1": ["CD4 Naive","CD8 Naive"],
 "KLF2": ["CD4 Naive","CD8 Naive"], "FOXO1": ["CD4 Naive","CD8 Naive"],
 "FOXP3": ["Treg"], "IKZF2": ["Treg"],
 "TBX21": ["NK","NK CD56bright","CD8 Memory"], "EOMES": ["NK","NK CD56bright","CD8 Memory"],
 "ID2": ["NK","ILC"], "RORC": ["MAIT","NKT","ILC"], "ZBTB16": ["MAIT","NKT","ILC"],
 "GATA3": ["CD4 Naive","CD4 Memory","ILC"], "RUNX3": ["CD8 Memory","CD8 Naive","NK"],
 "GATA1": ["HSPC"], "GATA2": ["HSPC"], "TAL1": ["HSPC"], "MYB": ["HSPC"], "KLF1": ["HSPC"],
}
cts = [str(x) for x in F["cell_types"]]
CM = F["control_mean"]                       # (18, 666) PBS mean regulon activity
Z = (CM - CM.mean(0)) / (CM.std(0) + 1e-12)  # z across cell types, per regulon
ridx = {g: i for i, g in enumerate(kept666)}
out = []
for tf, exp in RUBRIC.items():
    if tf not in ridx:
        out.append(dict(tf=tf, present=False)); continue
    z = Z[:, ridx[tf]]
    order = np.argsort(-z)
    rank = {cts[j]: int(r + 1) for r, j in enumerate(order)}
    ex = [e for e in exp if e in rank]
    out.append(dict(tf=tf, present=True, expected="; ".join(ex),
                    top_cell_type=cts[order[0]], top_z=round(float(z[order[0]]), 3),
                    best_expected_rank=min(rank[e] for e in ex) if ex else np.nan,
                    median_expected_rank=float(np.median([rank[e] for e in ex])) if ex else np.nan,
                    expected_max_z=round(float(max(z[cts.index(e)] for e in ex)), 3) if ex else np.nan,
                    hit_top1=bool(cts[order[0]] in ex),
                    hit_top3=bool(any(rank[e] <= 3 for e in ex))))
I = pd.DataFrame(out)
I.to_csv(f"{D}/celltype_identity_tfs.csv", index=False)
pres = I[I.present == True]
print("\nIDENTITY RUBRIC:", len(pres), "of", len(RUBRIC), "TFs present in the 666")
print("  argmax cell type is an expected one:", int(pres.hit_top1.sum()), "/", len(pres))
print("  an expected cell type in the top 3 :", int(pres.hit_top3.sum()), "/", len(pres))
print(pres[["tf","expected","top_cell_type","top_z","best_expected_rank","hit_top1"]].to_string(index=False))

top = []
for i, ct in enumerate(cts):
    o = np.argsort(-Z[i])[:6]
    top.append(dict(cell_type=ct, top6=", ".join(f"{kept666[j]} ({Z[i, j]:+.2f})" for j in o)))
pd.DataFrame(top).to_csv(f"{D}/celltype_identity_top.csv", index=False)
print("\nTOP 6 MOST CELL-TYPE-SPECIFIC REGULONS PER CELL TYPE (control cells)")
for t in top: print(f"  {t['cell_type']:24s} {t['top6']}")
