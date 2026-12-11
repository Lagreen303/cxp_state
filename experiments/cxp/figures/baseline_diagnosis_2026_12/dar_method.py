#!/usr/bin/env python
"""Differential activation / expression layer, two test levels, both feature spaces.

Contrast is treated versus CONTROL (PBS) within a cell type -- the contrast a volcano
plot needs, and the one the response decomposition is about.  (The existing calibration
DE layer uses a vs-rest contrast, which removes the common mode by construction; both
are reported in de_layer_comparison.csv.)

Two test levels, applied IDENTICALLY to the 666 regulons and the 2,000-gene HVG panel:

  per-cell   Mann-Whitney U on individual cells, BH across features.  Matches the
             existing analysis; anti-conservative because cells are not independent.
  donor      paired test across donors on per-donor mean activity/expression
             (treated donor mean versus that donor's own PBS mean), BH across features.
             Respects the real unit of replication.

Both levels run on the SAME subsampled cells so the comparison is like for like.
All 12 donors are used: this is a statement about the data, not about the model, and
the calibration weights on held-out donors are untouched.

Outputs: dar_<space>.npz (delta, q_percell, q_donor, t_donor per cell type x cytokine
x feature) and de_layer_comparison.csv
"""
from __future__ import annotations
import sys, time, numpy as np, pandas as pd, h5py
import scipy.sparse as sp
from scipy import stats
from pathlib import Path

BD = Path(__file__).resolve().parent
CXPW = Path("/iridisfs/ddnb/Luke/cellxpathway")
REG = [CXPW / "outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_train2.h5ad",
       CXPW / "outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_test2.h5ad"]
GENE = CXPW / "outputs/v2/shared/parse_atlas_state_hvg2000.h5ad"
CTRL, NMAX, SEED = "PBS", 50, 20261209
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

def cat(f, name):
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        c = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g["categories"][:]])
        return c[g["codes"][:]]
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in g[:]])

def pick(ct, cy, dn):
    """<=NMAX cells per (donor, cell type, condition), reproducible."""
    rng = np.random.default_rng(SEED)
    key = pd.DataFrame({"c": ct, "k": cy, "d": dn})
    out = []
    for _, idx in key.groupby(["c", "k", "d"], sort=True).indices.items():
        out.append(idx if idx.size <= NMAX else rng.choice(idx, NMAX, replace=False))
    return np.sort(np.concatenate(out))

def load_regulon():
    Xs, cts, cys, dns = [], [], [], []
    for p in REG:
        with h5py.File(p, "r") as f:
            vk = f["var"].attrs.get("_index", "_index")
            feat = np.array([x.decode() for x in f["var"][vk][:]])
            ct = np.char.replace(cat(f, "cell_type").astype(str), "/", "_")
            cy, dn = cat(f, "cytokine"), cat(f, "donor")
            sel = pick(ct, cy, dn)
            Xs.append(np.asarray(f["X"][:], dtype=np.float32)[sel])
            cts.append(ct[sel]); cys.append(cy[sel]); dns.append(dn[sel])
        log(f"  regulon {p.name}: kept {Xs[-1].shape[0]}")
    return (np.vstack(Xs), feat, np.concatenate(cts), np.concatenate(cys), np.concatenate(dns))

def load_gene():
    with h5py.File(GENE, "r") as f:
        vk = f["var"].attrs.get("_index", "_index")
        feat = np.array([x.decode() for x in f["var"][vk][:]])
        ct = np.char.replace(cat(f, "cell_type").astype(str), "/", "_")
        cy, dn = cat(f, "cytokine"), cat(f, "donor")
        sel = pick(ct, cy, dn)
        keep = np.zeros(len(ct), bool); keep[sel] = True
        Xi, Xp, Xd = f["X"]["indices"], f["X"]["indptr"], f["X"]["data"]
        blocks, B = [], 400_000
        for s in range(0, len(ct), B):
            e = min(s + B, len(ct))
            loc = np.where(keep[s:e])[0]
            if loc.size == 0: continue
            p0, p1 = int(Xp[s]), int(Xp[e])
            blk = sp.csr_matrix((Xd[p0:p1], Xi[p0:p1], Xp[s:e + 1] - p0),
                                shape=(e - s, len(feat)))[loc]
            blocks.append(blk)
        X = sp.vstack(blocks).tocsr()
    log(f"  gene: kept {X.shape[0]}")
    return X, feat, ct[sel], cy[sel], dn[sel]

def bh(p):
    p = np.asarray(p, dtype=np.float64); p[~np.isfinite(p)] = 1.0
    o = np.argsort(p); m = p.size
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)

rows = []
for space in ("regulon", "gene"):
    X, feat, ct, cy, dn = load_regulon() if space == "regulon" else load_gene()
    dense = not sp.issparse(X)
    cell_types = np.array(sorted(set(ct.tolist())))
    cytokines = np.array(sorted(set(cy.tolist()) - {CTRL}))
    nT, nK, nF = len(cell_types), len(cytokines), len(feat)
    donors = np.array(sorted(set(dn.tolist())))
    log(f"[{space}] {X.shape[0]} cells, {nF} features, {nT} cell types, {nK} cytokines, {len(donors)} donors")
    DELTA = np.full((nT, nK, nF), np.nan, np.float32)
    QC = np.ones((nT, nK, nF), np.float32); QD = np.ones((nT, nK, nF), np.float32)
    TD = np.full((nT, nK, nF), np.nan, np.float32); ND = np.zeros((nT, nK), np.int16)
    for ti, t in enumerate(cell_types):
        mt = ct == t
        ci = np.where(mt & (cy == CTRL))[0]
        if ci.size < 20: continue
        C = np.asarray(X[ci].todense()) if not dense else X[ci]
        cdon = dn[ci]
        cmu = {d: C[cdon == d].mean(0) for d in donors if (cdon == d).sum() >= 5}
        for ki, k in enumerate(cytokines):
            ti_ = np.where(mt & (cy == k))[0]
            if ti_.size < 10: continue
            T = np.asarray(X[ti_].todense()) if not dense else X[ti_]
            DELTA[ti, ki] = T.mean(0) - C.mean(0)
            QC[ti, ki] = bh(stats.mannwhitneyu(T, C, axis=0, alternative="two-sided").pvalue)
            tdon = dn[ti_]
            paired = [T[tdon == d].mean(0) - cmu[d] for d in donors
                      if d in cmu and (tdon == d).sum() >= 5]
            ND[ti, ki] = len(paired)
            if len(paired) >= 3:
                P = np.vstack(paired)
                r = stats.ttest_1samp(P, 0.0, axis=0)
                TD[ti, ki] = r.statistic
                QD[ti, ki] = bh(r.pvalue)
        log(f"  [{space}] {t}")
    np.savez_compressed(BD / f"dar_{space}.npz", cell_types=cell_types, cytokines=cytokines,
                        features=feat, delta=DELTA, q_percell=QC, q_donor=QD, t_donor=TD,
                        n_donor=ND, n_max_per_group=NMAX, seed=SEED)
    ok = np.isfinite(DELTA).all(2)
    for lvl, Q in (("per-cell", QC), ("donor"
                                      , QD)):
        ns = (Q < 0.05).sum(2).astype(float); ns[~ok] = np.nan
        rows.append(dict(space=space, level=lvl, n_feat=nF, n_cond=int(ok.sum()),
                         median_n_sig=float(np.nanmedian(ns)), mean_n_sig=float(np.nanmean(ns)),
                         median_frac_sig=float(np.nanmedian(ns) / nF),
                         frac_cond_zero_sig=float(np.nanmean(ns == 0))))
        log(f"  [{space}/{lvl}] median sig {np.nanmedian(ns):.1f} of {nF}")
    del X
D = pd.DataFrame(rows)
D.to_csv(BD / "de_layer_comparison.csv", index=False)
print(D.to_string(index=False))
