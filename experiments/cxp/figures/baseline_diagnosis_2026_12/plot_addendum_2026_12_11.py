#!/usr/bin/env python
"""Regenerates the two 2026-12-11 addendum figures from the CSVs in this directory.

  figure_null_transfer_v2.png    <- external_null_transfer{,_coexpr_0-9,_matched_3-9}.csv
  figure_scope_and_lowrank.png   <- scope_audit.csv, lowrank_interaction.csv

Both were first produced inline; this script is the reproducible form.
Usage: python plot_addendum_2026_12_11.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BD = Path(__file__).resolve().parent
C_REAL, C_MATCH, C_CO = "#1b4f9c", "#ababab", "#d35400"
KEY = ["dataset", "cytokine", "cell_type"]

# ---------------------------------------------------------------- figure 1
ALL = pd.concat([pd.read_csv(BD / f) for f in
                 ["external_null_transfer_coexpr_0-9.csv",
                  "external_null_transfer_matched_3-9.csv",
                  "external_null_transfer.csv"]], ignore_index=True)
ALL["kind"] = ALL["kind"].replace({"matched null": "matched"})  # old 3 seeds carried a different label
ALL = ALL.drop_duplicates(subset=["network"] + KEY)
real = ALL[ALL.kind == "real"].set_index(KEY)

rows = []
for kind in ["coexpr", "matched"]:
    nm = ALL[ALL.kind == kind].groupby(KEY)[["sign_agree", "pearson", "cosine"]].mean()
    j = real[["sign_agree", "pearson", "cosine"]].join(nm, how="inner", lsuffix="_r", rsuffix="_n")
    for m in ["sign_agree", "pearson", "cosine"]:
        d = j[f"{m}_r"] - j[f"{m}_n"]
        rows.append(dict(null=kind, metric=m, n_pairs=len(j), real=j[f"{m}_r"].mean(),
                         null_mean=j[f"{m}_n"].mean(), diff=d.mean(),
                         frac_real_wins=(d > 0).mean(),
                         p=stats.wilcoxon(j[f"{m}_r"], j[f"{m}_n"]).pvalue,
                         n_seeds=ALL[ALL.kind == kind].network.nunique()))
S = pd.DataFrame(rows)

prows = []
for kind in ["coexpr", "matched"]:
    nm = ALL[ALL.kind == kind].groupby(KEY)[["sign_agree", "pearson"]].mean()
    j = real[["sign_agree", "pearson"]].join(nm, how="inner", lsuffix="_r", rsuffix="_n").reset_index()
    for ds, g in j.groupby("dataset"):
        prows.append(dict(null=kind, dataset=ds, n_ct=len(g),
                          sign_real=g.sign_agree_r.mean(), sign_null=g.sign_agree_n.mean(),
                          pear_real=g.pearson_r.mean(), pear_null=g.pearson_n.mean()))
P = pd.DataFrame(prows)
S.to_csv(BD / "null_transfer_two_controls.csv", index=False)
P.to_csv(BD / "null_transfer_by_dataset.csv", index=False)

fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.5), gridspec_kw={"width_ratios": [0.92, 1.25, 1.25]})
a = axs[0]
xx, w = np.arange(3), 0.26
mets = ["sign_agree", "pearson", "cosine"]
series = [("CollecTRI", C_REAL, [real[m].mean() for m in mets])]
nseed = ALL.groupby("kind").network.nunique()
for kind, col, nm in [("matched", C_MATCH, f"expression-matched null ({nseed['matched']} seeds)"),
                      ("coexpr", C_CO, f"co-expression modules ({nseed['coexpr']} seeds)")]:
    g = ALL[ALL.kind == kind].groupby(KEY)[mets].mean()
    series.append((nm, col, [g.loc[real.index.intersection(g.index), m].mean() for m in mets]))
for k, (nm, col, vals) in enumerate(series):
    a.bar(xx + (k - 1) * w, vals, w, color=col, label=nm, zorder=2)
a.set_ylim(0, 0.78)
a.axhline(0.5, color="#555", lw=0.8, ls=":", zorder=1)
a.text(0.03, 0.508, "chance (sign)", fontsize=6.4, color="#555", transform=a.get_yaxis_transform())
def fmt(r):
    p = r.p.iloc[0]
    ptxt = "p<1e-4" if p < 1e-4 else f"p={p:.3f}"
    return f"{-r['diff'].iloc[0]:+.3f}, {ptxt}" + (" n.s." if p > 0.05 else "")
for i, m in enumerate(["sign_agree", "pearson"]):
    a.annotate(fmt(S[(S.null == 'matched') & (S.metric == m)]), (i, 0.665), fontsize=6.2, color="#555", ha="center")
    a.annotate(fmt(S[(S.null == 'coexpr') & (S.metric == m)]), (i, 0.715), fontsize=6.2, color=C_CO, ha="center")
a.set_xticks(xx); a.set_xticklabels(["sign\nagreement", "Pearson", "cosine"], fontsize=7.6)
a.set_ylabel("Parse to external agreement", fontsize=8)
a.set_title("Paired over 52 dataset x cell type\n(control minus CollecTRI, Wilcoxon signed rank)", fontsize=8.6, pad=5)

for ax_, metric, ttl in [(axs[1], "sign", "Sign agreement"), (axs[2], "pear", "Pearson")]:
    ds = sorted(P.dataset.unique()); y = np.arange(len(ds)); h = 0.26
    pick = lambda n, col: [P[(P.null == n) & (P.dataset == d)][col].iloc[0] for d in ds]
    ax_.barh(y + h, pick("matched", f"{metric}_real"), h, color=C_REAL, zorder=2)
    ax_.barh(y, pick("matched", f"{metric}_null"), h, color=C_MATCH, zorder=2)
    ax_.barh(y - h, pick("coexpr", f"{metric}_null"), h, color=C_CO, zorder=2)
    ax_.set_yticks(y); ax_.set_yticklabels([d.replace(" GSE96583", " (IFN-beta)") for d in ds], fontsize=7)
    ax_.set_title(ttl, fontsize=9, pad=6); ax_.invert_yaxis()
    ax_.set_xlabel("Parse to external agreement", fontsize=8)
    if metric == "sign":
        ax_.axvline(0.5, color="#555", lw=0.8, ls=":", zorder=1); ax_.set_xlim(0.40, 0.72)
    else:
        ax_.axvline(0, color="#555", lw=0.8, zorder=1)
for ax_, l in zip(axs, "abc"):
    ax_.text(0.015, 0.995, l, transform=ax_.transAxes, fontsize=10, fontweight="bold", va="top")
fig.text(0.006, 0.985, "Transfer of a Parse-derived response library under the real prior "
                       "and two matched network controls", fontsize=11, va="top")
h_, l_ = a.get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, fontsize=8, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.062, right=0.995, top=0.805, bottom=0.195, wspace=0.30)
fig.savefig(BD / "figure_null_transfer_v2.png", dpi=300)
print("wrote figure_null_transfer_v2.png")

# ---------------------------------------------------------------- figure 2
SC = pd.read_csv(BD / "scope_audit.csv"); LR = pd.read_csv(BD / "lowrank_interaction.csv")
fig, axs = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
a = axs[0]; v = SC.sort_values("mean_sig_donor", ascending=False)
cols = ["#117a65" if s >= 50 else "#e67e22" if s >= 10 else "#a93226" for s in v.mean_sig_donor]
a.bar(np.arange(len(v)), v.mean_sig_donor, color=cols, width=0.9, zorder=2)
a.set_yscale("symlog", linthresh=1); a.set_xlim(-1, len(v))
a.set_xlabel("90 cytokines, ranked", fontsize=8)
a.set_ylabel("mean significant regulons per cell type\n(donor-level test)", fontsize=8)
a.set_title("Training signal is concentrated in a minority of cytokines", fontsize=9, pad=6)
for nm, (dx, dy) in {"IFN-beta": (26, 10), "IFN-gamma": (30, -14),
                     "TNF-alpha": (22, 26), "IL-11": (-6, 44)}.items():
    i = int(np.where(v.cytokine.to_numpy() == nm)[0][0]); yv = v.mean_sig_donor.iloc[i]
    col = "#117a65" if yv >= 50 else "#a93226"
    a.annotate(f"{nm} ({yv:.0f})", (i, yv), fontsize=6.6, color=col, xytext=(dx, dy),
               textcoords="offset points", ha="left",
               arrowprops=dict(arrowstyle="-", lw=0.6, color=col))
a.text(0.98, 0.93, f"{(SC.mean_sig_donor >= 50).sum()} of 90 reach 50+ significant regulons\n"
                   f"{(SC.mean_sig_donor < 1).sum()} of 90 reach fewer than 1",
       transform=a.transAxes, fontsize=7, color="#6e6e6e", ha="right", va="top")

a = axs[1]; L = LR[LR["rank"] >= 0].sort_values("rank")
a.plot(np.maximum(L["rank"], 0.5), L.WMSE, marker="o", ms=4, color=C_REAL, lw=1.5, zorder=3,
       label="low-rank interaction")
a.set_xscale("log")
cx = float(LR[LR["rank"] == -1].WMSE.iloc[0])
a.axhline(cx, color="#a93226", lw=1.4, ls="--", zorder=2, label=f"CxP model ({cx:.4f})")
a.axhline(float(L[L["rank"] == 0].WMSE.iloc[0]), color="#8f8f8f", lw=1.0, ls=":", zorder=1,
          label="additive (rank 0)")
r1 = float(L[L["rank"] == 1].WMSE.iloc[0])
a.annotate(f"rank 1: {r1:.4f}", (1, r1), fontsize=7, color=C_REAL, xytext=(14, 10),
           textcoords="offset points")
a.set_xlabel("rank of the interaction term (log scale)", fontsize=8)
a.set_ylabel("WMSE on held-out donors (lower is better)", fontsize=8)
a.set_title("A rank-1 interaction already beats the transition model", fontsize=9, pad=6)
a.legend(frameon=False, fontsize=7.4, loc="center right")
for ax_, l in zip(axs, "ab"):
    ax_.text(0.015, 0.99, l, transform=ax_.transAxes, fontsize=10, fontweight="bold", va="top")
fig.text(0.008, 0.985, "Scope of the training signal, and the minimal model the transition "
                       "model must beat", fontsize=11.2, va="top")
fig.subplots_adjust(left=0.085, right=0.99, top=0.845, bottom=0.125, wspace=0.26)
fig.savefig(BD / "figure_scope_and_lowrank.png", dpi=300)
print("wrote figure_scope_and_lowrank.png")
