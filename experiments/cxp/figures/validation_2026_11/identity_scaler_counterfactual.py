#!/usr/bin/env python
"""Counterfactual (v2, corrected gene-ID mapping): does the frozen per-gene /sd
weighting blunt lineage TF specificity?

Mapping chain, now explicit:
  canonical row i  <->  TSV.ensembl_id[i]  <->  TSV.symbol[i]  <->  atlas var_name (symbol)
gene_mean/gene_std are indexed on the 18,541 TSV DATA rows (header excluded).
CollecTRI membership gene_ids are Ensembl IDs.

v1 of this script read TSV column 0 (ensembl_id) and matched it against the atlas's
symbol index, mapping only 524 of 18,541 genes, and additionally included the header
row so the frozen arrays were off by one. Its 0/30 result was an artefact and is void.
"""
import h5py, numpy as np, pandas as pd, json, scipy.sparse as sp
from scipy.stats import mannwhitneyu

CXPW = "/iridisfs/ddnb/Luke/cellxpathway"
D = "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11"
ATLAS = "/iridisfs/ddnb/Luke/data/parse-10M-90cytokines/Parse_10M_PBMC_cytokines.h5ad"
TRAIN2 = {"Donor1","Donor2","Donor3","Donor4","Donor5","Donor6","Donor10","Donor11","Donor12"}
BLOCK = 250_000

T = pd.read_csv(f"{CXPW}/resources/canonical_genes.parse10m.protein_coding.tsv", sep="\t")
fs = np.load(f"{CXPW}/outputs/shared/frozen_scaling/collectri_e2_pre_lite_u2_v1.npz", allow_pickle=True)
gmean, gstd = fs["gene_mean"], fs["gene_std"]
assert len(T) == len(gmean), (len(T), len(gmean))
ens2row = {e: i for i, e in enumerate(T.ensembl_id.astype(str))}
row2sym = T.symbol.astype(str).to_numpy()
RUB = json.load(open(f"{D}/_rubric.json"))

with h5py.File(f"{CXPW}/resources/collectri.h5", "r") as f:
    pids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["pathway_ids"][:]]
    gids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["gene_ids"][:]]
    indptr, indices = f["membership/indptr"][:], f["membership/indices"][:]
ppos = {t: i for i, t in enumerate(pids)}
members = {}
for tf in RUB:
    if tf not in ppos: continue
    i = ppos[tf]
    m = [ens2row[gids[j]] for j in indices[indptr[i]:indptr[i+1]] if gids[j] in ens2row]
    if m: members[tf] = np.array(sorted(set(m)), dtype=np.int64)
need = np.array(sorted(set(int(x) for v in members.values() for x in v)), dtype=np.int64)
print(f"rubric TFs scoreable {len(members)} | distinct canonical target rows {len(need)}", flush=True)

with h5py.File(ATLAS, "r") as f:
    vkey = f["var"].attrs.get("_index", "_index")
    atlas_genes = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["var"][vkey][:]])
    apos = {g: i for i, g in enumerate(atlas_genes)}
    canon_cols = np.array([apos.get(s, -1) for s in row2sym], dtype=np.int64)
    pm = canon_cols >= 0
    canon_src, canon_dst = canon_cols[pm], np.where(pm)[0]
    print(f"canonical genes {len(T)} | present in atlas {int(pm.sum())} "
          f"({100*pm.mean():.1f}%) | rubric targets present {int(pm[need].sum())}/{len(need)}", flush=True)
    assert pm.sum() > 15000, "gene mapping still broken"
    def cat(name):
        g = f["obs"][name]
        if isinstance(g, h5py.Group):
            cats = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
            return cats[g["codes"][:]]
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]])
    ct, cy, dn = cat("cell_type"), cat("cytokine"), cat("donor")
    keep = (cy == "PBS") & np.isin(dn, list(TRAIN2))
    cell_types = np.array(sorted(set(ct[keep].tolist())))
    ti = {t: i for i, t in enumerate(cell_types)}
    print(f"PBS train2 cells {int(keep.sum())} | cell types {len(cell_types)}", flush=True)
    sums = np.zeros((len(cell_types), len(need)), dtype=np.float64)
    cnts = np.zeros(len(cell_types), dtype=np.int64)
    X = f["X"]; Xip, Xi, Xd = X["indptr"], X["indices"], X["data"]
    n = len(ct)
    for s in range(0, n, BLOCK):
        e = min(s + BLOCK, n)
        sel = np.where(keep[s:e])[0]
        if sel.size == 0: continue
        p0, p1 = int(Xip[s]), int(Xip[e])
        blk = sp.csr_matrix((Xd[p0:p1], Xi[p0:p1], Xip[s:e+1] - p0),
                            shape=(e - s, len(atlas_genes)))[sel]
        full = sp.lil_matrix((blk.shape[0], len(T)), dtype=np.float64)
        full[:, canon_dst] = blk[:, canon_src]
        full = full.tocsr()
        tot = np.asarray(full.sum(axis=1)).ravel(); tot[tot == 0] = 1.0
        full = sp.diags(1e4 / tot) @ full
        full.data = np.log1p(full.data)
        sub = np.asarray(full[:, need].todense())
        g = np.array([ti[x] for x in ct[s:e][sel]])
        np.add.at(cnts, g, 1)
        for k in range(len(cell_types)):
            m = g == k
            if m.any(): sums[k] += sub[m].sum(axis=0)
        print(f"  {e}/{n}", flush=True)

mean_expr = sums / np.maximum(cnts, 1)[:, None]
np.savez_compressed(f"{D}/celltype_mean_lognorm_rubric.npz", cell_types=cell_types,
                    canonical_rows=need, mean_expr=mean_expr, n_cells=cnts)
npos = {int(c): k for k, c in enumerate(need)}
rows = []
for variant in ("with_sd", "without_sd"):
    S = np.zeros((len(cell_types), len(members)))
    for j, (tf, cols) in enumerate(members.items()):
        k = np.array([npos[int(c)] for c in cols])
        num = mean_expr[:, k] - gmean[cols][None, :]
        if variant == "with_sd":
            sd = gstd[cols].copy(); sd[sd < 1e-8] = 1.0
            num = num / sd[None, :]
        S[:, j] = num.mean(axis=1)
    Z = (S - S.mean(0)) / (S.std(0) + 1e-12)
    for j, tf in enumerate(members):
        z = Z[:, j]; order = np.argsort(-z)
        rank = {cell_types[q]: r + 1 for r, q in enumerate(order)}
        ex = [x for x in RUB[tf] if x in rank]
        rows.append(dict(variant=variant, tf=tf, top=cell_types[order[0]],
                         best_expected_rank=min(rank[x] for x in ex) if ex else np.nan,
                         hit_top1=bool(cell_types[order[0]] in ex)))
R = pd.DataFrame(rows); R.to_csv(f"{D}/identity_scaler_counterfactual.csv", index=False)
for v in ("with_sd", "without_sd"):
    s = R[R.variant == v]
    print(f"{v:11s} hit {int(s.hit_top1.sum())}/{len(s)}  median best expected rank {s.best_expected_rank.median():.1f}")
piv = R.pivot(index="tf", columns="variant", values="hit_top1")
ch = piv[piv.with_sd != piv.without_sd]
print(f"\nTFs whose hit status changes when /sd is removed: {len(ch)}")
print(ch.to_string() if len(ch) else "  none")
# corrected gene_std hit-vs-miss comparison (the v1 figure used a broken index)
H = pd.read_csv(f"{D}/celltype_identity_tfs.csv")
hm = dict(zip(H.tf, H.hit_top1))
g = pd.DataFrame([dict(tf=tf, hit=bool(hm.get(tf)),
                       median_gene_std=float(np.median(gstd[cols][gstd[cols] > 0])))
                  for tf, cols in members.items() if tf in hm])
g.to_csv(f"{D}/rubric_target_gene_std.csv", index=False)
u, p = mannwhitneyu(g[~g.hit].median_gene_std, g[g.hit].median_gene_std, alternative="greater")
print(f"\nCORRECTED median target gene_std: HIT {g[g.hit].median_gene_std.median():.4f}  "
      f"MISS {g[~g.hit].median_gene_std.median():.4f}  (MISS>HIT p={p:.4f}, n={len(g)})")
