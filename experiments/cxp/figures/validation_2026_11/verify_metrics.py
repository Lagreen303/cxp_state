import json, sys
sys.path.insert(0, "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/figures/validation_2026_11")
from cellsimbench_cxp.metrics import verify_against_reference, drf, mse, pearson, sign_agreement, nir, pds
import numpy as np
rep = verify_against_reference("/iridisfs/ddnb/Luke/scFMs/external/cellsimbench/cellsimbench/core")
print(json.dumps(rep, indent=1))
print("ALL PRIMITIVES MATCH:", all(v["match"] for v in rep.values()))
# DRF sanity: positive control closer to truth than negative control -> DRF in (0,1]
rng=np.random.default_rng(1); truth=rng.normal(size=200)
pos = truth + 0.2*rng.normal(size=200); neg = rng.normal(size=200)
f_mse = lambda y: mse(y, truth)
f_pear = lambda y: pearson(y, truth)
print("DRF(MSE)     lower-is-better:", round(drf(f_mse, truth, pos, neg, False), 4))
print("DRF(Pearson) higher-is-better:", round(drf(f_pear, truth, pos, neg, True), 4))
print("perfect positive control -> DRF:", round(drf(f_mse, truth, truth, neg, False), 4))
print("useless positive control -> DRF:", round(drf(f_mse, truth, neg, neg, False), 4))
# retrieval sanity
T = rng.normal(size=(12, 50)); P = T + 0.05*rng.normal(size=(12, 50))
print("NIR mean (near-perfect preds):", round(float(np.mean(nir(P, T))), 3),
      "| shuffled:", round(float(np.mean(nir(T[rng.permutation(12)], T))), 3))
print("sign agreement, identical:", sign_agreement(truth, truth),
      "| inverted:", sign_agreement(-truth, truth))
