#!/usr/bin/env python
"""Compact volcano extract: per cell type, one cytokine, both spaces, both test levels."""
import numpy as np
from pathlib import Path
BD = Path(__file__).resolve().parent
NPZ = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
       "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
       "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
CYTO = "IFN-gamma"
CTS = ["CD14 Mono", "CD4 Memory", "NK", "B Naive"]
Z = np.load(NPZ, allow_pickle=True)
pred = Z["pred_delta"].astype(np.float32)
pcts = [str(x) for x in Z["cell_types"]]; pcys = [str(x) for x in Z["cytokines"]]
out = {}
for space in ("regulon", "gene"):
    d = np.load(BD / f"dar_{space}.npz", allow_pickle=True)
    ct = [str(x) for x in d["cell_types"]]; cy = [str(x) for x in d["cytokines"]]
    assert CYTO in cy, cy[:5]
    kj = cy.index(CYTO)
    for t in CTS:
        if t not in ct: print("missing", space, t); continue
        i = ct.index(t)
        dl = d["delta"][i, kj].astype(np.float16)
        qc = (-np.log10(np.clip(d["q_percell"][i, kj], 1e-300, 1))).astype(np.float16)
        qd = (-np.log10(np.clip(d["q_donor"][i, kj], 1e-300, 1))).astype(np.float16)
        out[f"{space}|{t}|delta"] = dl
        out[f"{space}|{t}|nlq_percell"] = qc
        out[f"{space}|{t}|nlq_donor"] = qd
        if space == "regulon":
            pm = pred[pcts.index(t), pcys.index(CYTO)]
            out[f"{space}|{t}|model_sign_ok"] = (np.sign(pm) == np.sign(d["delta"][i, kj])).astype(np.int8)
    out[f"{space}|features"] = np.asarray(d["features"]).astype(str)
out["cytokine"] = np.array([CYTO]); out["cell_types"] = np.array(CTS)
np.savez_compressed(BD / "volcano_extract.npz", **out)
import os; print("bytes", os.path.getsize(BD / "volcano_extract.npz"))
