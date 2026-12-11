#!/usr/bin/env python
"""Attribution revisited: individual cytokine and family level, with and without the
leading shared response component.

A cytokine's attribution score is the cosine between its 666-regulon Parse response and
a disease axis (the measured control-to-disease shift per cell type).  If most of the
response library points along one shared direction, every cytokine will score similarly
and the attribution reflects the common mode rather than cytokine identity.  Here the
leading right singular vector of each library is projected out and the attribution is
recomputed on identical axes.

Outputs (into this script's directory):
  attribution_common_mode.csv         disease x cytokine x library x mode
  attribution_family_common_mode.csv  disease x family  x library x mode
  attribution_rank_shift.csv          Spearman between raw and residual rankings
"""
from __future__ import annotations
import os, sys, numpy as np, pandas as pd, anndata as ad, yaml
from pathlib import Path
from scipy.stats import spearmanr

BD = Path(__file__).resolve().parent
CXPW = "/iridisfs/ddnb/Luke/cellxpathway"
NPZ = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
sys.path.insert(0, f"{CXPW}/scripts")

PEREZ_TO_PARSE = {
    "B cell": ["B Naive", "B Intermediate_Memory"],
    "CD4-positive, alpha-beta T cell": ["CD4 Naive", "CD4 Memory", "Treg"],
    "CD8-positive, alpha-beta T cell": ["CD8 Naive", "CD8 Memory"],
    "classical monocyte": ["CD14 Mono"], "non-classical monocyte": ["CD16 Mono"],
    "conventional dendritic cell": ["cDC"], "plasmacytoid dendritic cell": ["pDC"],
    "natural killer cell": ["NK", "NK CD56bright"], "plasmablast": ["Plasmablast"],
    "progenitor cell": ["HSPC"]}
DSETS = {
 "SLE": (f"{CXPW}/outputs/sle_perez/v2_collectri/perez_x_cxp_raw.h5ad",
         "cell_type", "condition", "normal", {"systemic lupus erythematosus": "SLE"}, PEREZ_TO_PARSE),
 "RA":  (f"{CXPW}/outputs/ra_blood_state/v2_collectri/ra_blood_x_cxp_raw.h5ad",
         "cxp_cell_type", "condition", "control", {"rheumatoid_arthritis": "RA"}, None),
 "autoab": (f"{CXPW}/outputs/autoab_covid_state/v2_collectri/autoab_covid_x_cxp_raw.h5ad",
         "cxp_cell_type", "condition", "control",
         {"critical_covid": "critical COVID", "critical_covid_antiIFN": "critical COVID anti-IFN"}, None),
 "combat": (f"{CXPW}/outputs/combat_state/v2_collectri/combat_x_cxp_raw.h5ad",
         "cxp_cell_type", "condition", "control",
         {"severe_covid": "severe COVID", "critical_covid": "critical COVID (COMBAT)",
          "sepsis": "sepsis", "influenza": "influenza"}, None)}
MIN_CELLS = 50

Z = np.load(NPZ, allow_pickle=True)
real, pred = Z["real_delta"].astype(np.float64), Z["pred_delta"].astype(np.float64)
pcts = [str(x) for x in Z["cell_types"]]; cys = [str(x) for x in Z["cytokines"]]
paths = [str(x) for x in Z["pathways"]]
nC, nK, nF = real.shape
VALID = np.isfinite(real).all(2) & np.isfinite(pred).all(2)

def strip_common(L):
    """Project out the leading right singular vector of the library."""
    F = L.reshape(nC * nK, nF)[VALID.ravel()]
    F = F[np.isfinite(F).all(1)]
    _, s, Vt = np.linalg.svd(F - 0.0, full_matrices=False)
    v1 = Vt[0]
    out = L - (L @ v1)[:, :, None] * v1[None, None, :]
    return out, v1, float(s[0] ** 2 / (s ** 2).sum())

pred_r, v1p, fp = strip_common(pred)
real_r, v1r, fr = strip_common(real)
print(f"PC1 share: model {fp:.3f}, observed {fr:.3f}; |cos(v1_model, v1_obs)| = "
      f"{abs(float(v1p @ v1r)):.3f}", flush=True)

LIBS = {("model", "raw"): pred, ("model", "common mode removed"): pred_r,
        ("observed", "raw"): real, ("observed", "common mode removed"): real_r}

def resp(lib, parse_cts):
    ix = [pcts.index(x) for x in parse_cts if x in pcts]
    return None if not ix else lib[ix].mean(0)

def cosv(A, b):
    nb = np.linalg.norm(b); na = np.linalg.norm(A, axis=1)
    return np.where(na > 1e-9, (A @ b) / np.maximum(na * nb, 1e-12), 0.0)

rows = []
for tag, (h5, ctcol, ccol, ctrl, arms, ctmap) in DSETS.items():
    if not os.path.exists(h5):
        print(f"{tag}: MISSING {h5}", flush=True); continue
    A = ad.read_h5ad(h5)
    X = np.asarray(A.X.todense()) if hasattr(A.X, "todense") else np.asarray(A.X)
    if list(A.var_names) != paths:
        ix = [list(A.var_names).index(p) for p in paths]
        X = X[:, ix]
    ct = A.obs[ctcol].astype(str).to_numpy(); cond = A.obs[ccol].astype(str).to_numpy()
    for arm, label in arms.items():
        for ctype in sorted(set(ct)):
            parse_cts = (ctmap.get(ctype, []) if ctmap else ([ctype] if ctype in pcts else []))
            if not parse_cts: continue
            mc = (ct == ctype) & (cond == ctrl); md = (ct == ctype) & (cond == arm)
            if mc.sum() < MIN_CELLS or md.sum() < MIN_CELLS: continue
            axis = X[md].mean(0) - X[mc].mean(0)
            if np.linalg.norm(axis) < 1e-9: continue
            for (libname, mode), lib in LIBS.items():
                R = resp(lib, parse_cts)
                if R is None: continue
                cs = cosv(R, axis)
                for j, cy in enumerate(cys):
                    rows.append(dict(disease=label, dataset=tag, cell_type=ctype,
                                     library=libname, mode=mode, cytokine=cy,
                                     cosine=float(cs[j])))
    print(f"{tag}: {len(rows):,} rows", flush=True)

D = pd.DataFrame(rows)
AGG = D.groupby(["disease", "library", "mode", "cytokine"], as_index=False).cosine.mean()
AGG.to_csv(BD / "attribution_common_mode.csv", index=False)

fam = yaml.safe_load(open(f"{CXPW}/configs/resource/cytokine_families.yaml"))["families"]
c2f = {c: f for f, v in fam.items() for c in v["members"]}
AGG["family"] = AGG.cytokine.map(c2f)
FAM = (AGG.dropna(subset=["family"])
          .groupby(["disease", "library", "mode", "family"], as_index=False).cosine.mean())
FAM.to_csv(BD / "attribution_family_common_mode.csv", index=False)

sh = []
for (dis, lib), g in AGG.groupby(["disease", "library"]):
    a = g[g["mode"] == "raw"].set_index("cytokine").cosine
    b = g[g["mode"] == "common mode removed"].set_index("cytokine").cosine.reindex(a.index)
    rho = spearmanr(a, b).statistic
    sh.append(dict(disease=dis, library=lib, spearman_raw_vs_residual=float(rho),
                   top_driver_raw=a.idxmax(), top_driver_residual=b.idxmax(),
                   top_opposer_raw=a.idxmin(), top_opposer_residual=b.idxmin(),
                   median_abs_raw=float(a.abs().median()),
                   median_abs_residual=float(b.abs().median())))
S = pd.DataFrame(sh)
S.to_csv(BD / "attribution_rank_shift.csv", index=False)
print(S.to_string(index=False))
print("\nFamily level, SLE and critical COVID:")
print(FAM[FAM.disease.isin(["SLE", "critical COVID"])]
      .pivot_table(index=["disease", "family"], columns=["library", "mode"], values="cosine")
      .round(3).to_string())
