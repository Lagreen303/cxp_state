
import numpy as np, pandas as pd, yaml
from pathlib import Path
BD = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12")
NPZ = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
Z = np.load(NPZ, allow_pickle=True)
real, pred = Z["real_delta"].astype(np.float64), Z["pred_delta"].astype(np.float64)
paths = np.array([str(x) for x in Z["pathways"]])
nC, nK, nF = real.shape
VALID = np.isfinite(real).all(2) & np.isfinite(pred).all(2)
rows = []
for name, L in (("observed", real), ("model", pred)):
    F = L.reshape(nC*nK, nF)[VALID.ravel()]; F = F[np.isfinite(F).all(1)]
    _, s, Vt = np.linalg.svd(F, full_matrices=False); v = Vt[0]
    if (F @ v).mean() < 0: v = -v
    for i in np.argsort(-np.abs(v))[:30]:
        rows.append(dict(library=name, regulon=paths[i], loading=float(v[i]),
                         pc1_share=float(s[0]**2/(s**2).sum())))
pd.DataFrame(rows).to_csv(BD / "pc1_loadings.csv", index=False)
print("ok")
