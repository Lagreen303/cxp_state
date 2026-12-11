#!/usr/bin/env python
"""What IS the leading shared component of the response library?"""
import numpy as np, pandas as pd, yaml
from pathlib import Path
BD = Path(__file__).resolve().parent
CXPW = "/iridisfs/ddnb/Luke/cellxpathway"
NPZ = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
Z = np.load(NPZ, allow_pickle=True)
real, pred = Z["real_delta"].astype(np.float64), Z["pred_delta"].astype(np.float64)
cys = [str(x) for x in Z["cytokines"]]; paths = np.array([str(x) for x in Z["pathways"]])
nC, nK, nF = real.shape
VALID = np.isfinite(real).all(2) & np.isfinite(pred).all(2)

def v1_of(L):
    F = L.reshape(nC * nK, nF)[VALID.ravel()]
    F = F[np.isfinite(F).all(1)]
    _, s, Vt = np.linalg.svd(F, full_matrices=False)
    v = Vt[0]
    if (F @ v).mean() < 0: v = -v
    return v, float(s[0] ** 2 / (s ** 2).sum())

rows = []
for name, L in (("observed", real), ("model", pred)):
    v, f = v1_of(L)
    o = np.argsort(-np.abs(v))[:20]
    rows.append(dict(library=name, pc1_share=f,
                     top20="; ".join(f"{paths[i]}{'+' if v[i]>0 else '-'}" for i in o)))
    # which cytokines load most on it?
    load = np.nanmean(np.where(VALID[:, :, None], L, np.nan) @ v, axis=0)
    ordc = np.argsort(-load)
    print(f"\n[{name}] PC1 share {f:.3f}")
    print("  top 20 regulons:", ", ".join(f"{paths[i]}({v[i]:+.3f})" for i in o))
    print("  cytokines loading HIGHEST:", ", ".join(f"{cys[j]}({load[j]:+.3f})" for j in ordc[:10]))
    print("  cytokines loading LOWEST :", ", ".join(f"{cys[j]}({load[j]:+.3f})" for j in ordc[-6:]))
    # correlation of v1 with the mean type I interferon response
    fam = yaml.safe_load(open(f"{CXPW}/configs/resource/cytokine_families.yaml"))["families"]
    for fname in ("type_I_interferon", "type_II_interferon", "TNF_superfamily", "common_gamma_chain"):
        mem = [c for c in fam[fname]["members"] if c in cys]
        idx = [cys.index(c) for c in mem]
        mr = np.nanmean(np.where(VALID[:, :, None], L, np.nan)[:, idx], axis=(0, 1))
        print(f"  cos(PC1, mean {fname} response) = "
              f"{float(mr @ v / (np.linalg.norm(mr) * np.linalg.norm(v))):+.3f}  (n={len(mem)})")
pd.DataFrame(rows).to_csv(BD / "pc1_identity.csv", index=False)
