#!/usr/bin/env python
"""figure_external_predictor_concordance.png -- matched training lookup EXCLUDED (standing
decision, 2026-12-10).  Rebuilt 2026-12-11 from external_predictor_sign_concordance.csv.

Cell (i,j) is the mean, over the dataset's cell types, of the fraction of the 666 regulons on
which predictors i and j assign the same sign to the mean response per cell type (delta versus
control).  'observed' is the measured external response.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BD = Path(__file__).resolve().parent
EP = pd.read_csv(BD / "external_predictor_sign_concordance.csv")
E = EP[(EP.a != "matched training lookup") & (EP.b != "matched training lookup")
       & (EP.a != "CxP model up-set")]
ORD = ["observed", "CxP model", "cytokine mean", "additive", "cell-type mean"]
SH = {"observed": "observed", "CxP model": "CxP", "cytokine mean": "cytokine\nmean",
      "additive": "additive", "cell-type mean": "cell-type\nmean"}

def mat(sub, val="concordance"):
    M = np.full((len(ORD), len(ORD)), np.nan)
    for i, x in enumerate(ORD):
        for j, y in enumerate(ORD):
            if i == j: M[i, j] = 1.0; continue
            s = sub[((sub.a == x) & (sub.b == y)) | ((sub.a == y) & (sub.b == x))]
            if len(s): M[i, j] = s[val].mean()
    return M

dss = ["Kang GSE96583", "GSE178429", "GSE205095", "GSE289019", "GSE233917"]
fig, axs = plt.subplots(1, 6, figsize=(17.4, 3.5), gridspec_kw={"width_ratios": [1] * 5 + [0.06]})
for k, ds in enumerate(dss):
    sub = E[E.dataset == ds]; M = mat(sub); ax = axs[k]
    im = ax.imshow(M, cmap=plt.get_cmap("RdYlBu_r"), vmin=0.45, vmax=1.0)
    for i in range(len(ORD)):
        for j in range(len(ORD)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6.6,
                        color="white" if (M[i, j] > 0.86 or M[i, j] < 0.52) else "#111")
    ax.set_xticks(range(len(ORD))); ax.set_yticks(range(len(ORD)))
    ax.set_xticklabels([SH[o] for o in ORD], fontsize=5.8, rotation=45, ha="right")
    ax.set_yticklabels([SH[o] for o in ORD] if k == 0 else [], fontsize=5.8)
    ax.set_title(f"{ds.replace(' GSE96583', '')}\n{sub.cytokine.iloc[0]}, "
                 f"{sub.cell_type.nunique()} cell types", fontsize=7.8, pad=5)
    ax.tick_params(length=0)
fig.colorbar(im, cax=axs[5]).set_label("mean sign concordance over 666 regulons", fontsize=7.5)
axs[5].tick_params(labelsize=6.5)
fig.text(0.004, 0.97, "Pairwise sign concordance between the model, the training-derived "
                      "baselines and the observed response", fontsize=11, va="top")
fig.subplots_adjust(left=0.062, right=0.93, top=0.70, bottom=0.21, wspace=0.12)
fig.savefig(BD / "figure_external_predictor_concordance.png", dpi=300)
pd.DataFrame(mat(E), index=ORD, columns=ORD).to_csv(BD / "predictor_concordance_pooled.csv")
print("wrote figure_external_predictor_concordance.png")
