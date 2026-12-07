#!/usr/bin/env python3
"""Biological validation of the IFN-beta response in CollecTRI regulon space.

Checks, for both the OBSERVED and the PREDICTED pseudobulk delta, in both the
Parse internal holdout (IFN-beta arm) and the Kang external dataset:

  1. DIRECTION      STAT1, STAT2, IRF9, IRF7 up in every cell type (IRF1 usually up).
                    STAT1/STAT2/IRF9 are the ISGF3 complex that IFN-beta activates;
                    IRF7 is itself an ISG, so it rises as a feed-forward secondary.
  2. RANK           Where each sits in the descending ranking of all 666 regulons.
  3. MAGNITUDE      ISGF3-core response should be largest in monocytes/DC (and pDC
                    where present) and smaller but still positive in T/B/NK.
  4. AGREEMENT      The observed delta is scored FIRST, so the ground truth is known
                    to show the pattern before the model is judged against it.

Inputs are the cached delta tensors written by cxp_sign_concordance.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Default sets are the type-I (IFN-beta) rubric: ISGF3 = STAT1/STAT2/IRF9 is the
# complex IFN-beta activates, IRF7 is itself an ISG and rises as a feed-forward
# secondary, IRF1 usually rises too. For type-II (IFN-gamma) the axis is the STAT1
# homodimer (GAF) on GAS elements with IRF1 as the canonical primary target, while
# STAT2/IRF9/IRF7 are type-I-specific and should be reported, not required -- pass
# --core-tfs / --optional-tfs / --magnitude-tfs to switch rubric.
ISGF3 = ["STAT1", "STAT2", "IRF9"]
SECONDARY = ["IRF7"]
OPTIONAL = ["IRF1"]
CORE = ISGF3 + SECONDARY          # required up in every cell type
ALL_TF = ISGF3 + SECONDARY + OPTIONAL

MYELOID = {"CD14 Mono", "CD16 Mono", "cDC", "pDC"}
EXCLUDE_FROM_ORDERING = {"HSPC"}   # progenitor, neither myeloid nor lymphoid

BLUE = "#1f6fb4"
ORANGE = "#c1611f"
RED = "#b03030"
GREY = "#8c8c8c"


def load(npz_path: Path, cytokine: str | None):
    z = np.load(npz_path, allow_pickle=True)
    pw = np.array([str(x) for x in z["pathways"]])
    cts = [str(x) for x in z["cell_types"]]
    cys = [str(x) for x in z["cytokines"]]
    j = cys.index(cytokine) if cytokine else 0
    return {
        "real": z["real_delta"][:, j, :].astype(np.float64),
        "pred": z["pred_delta"][:, j, :].astype(np.float64),
        "cell_types": cts,
        "pathways": pw,
        "n_cells": z["n_cells"][:, j],
        "n_ctrl": z["n_ctrl"],
        "cytokine": cys[j],
    }


def rank_rows(d: dict, which: str, dataset: str) -> pd.DataFrame:
    """Rank 1 = most strongly UP among all regulons."""
    M = d[which]
    pw = d["pathways"]
    idx = {t: int(np.flatnonzero(pw == t)[0]) for t in ALL_TF if (pw == t).any()}
    rows = []
    for i, ct in enumerate(d["cell_types"]):
        v = M[i]
        if not np.isfinite(v).all():
            continue
        order = np.argsort(-v)                 # descending
        rank_of = np.empty(len(v), dtype=int)
        rank_of[order] = np.arange(1, len(v) + 1)
        for t, j in idx.items():
            rows.append(
                {
                    "dataset": dataset,
                    "source": "observed" if which == "real" else "predicted",
                    "cell_type": ct,
                    "tf": t,
                    "delta": float(v[j]),
                    "rank": int(rank_of[j]),
                    "pct_from_top": 100.0 * (rank_of[j] - 1) / (len(v) - 1),
                    "n_cells_pert": int(d["n_cells"][i]),
                    "n_cells_ctrl": int(d["n_ctrl"][i]),
                    "n_regulons": int(len(v)),
                }
            )
    return pd.DataFrame(rows)


def isgf3_score(df: pd.DataFrame) -> pd.DataFrame:
    """Mean delta over the ISGF3 core (STAT1, STAT2, IRF9) per cell type."""
    s = (
        df[df.tf.isin(ISGF3)]
        .groupby(["dataset", "source", "cell_type"], as_index=False)
        .agg(isgf3_mean_delta=("delta", "mean"),
             isgf3_mean_rank=("rank", "mean"),
             n_cells_pert=("n_cells_pert", "first"),
             n_cells_ctrl=("n_cells_ctrl", "first"))
    )
    s["min_arm"] = s[["n_cells_pert", "n_cells_ctrl"]].min(axis=1)
    s["compartment"] = np.where(
        s.cell_type.isin(MYELOID), "myeloid",
        np.where(s.cell_type.isin(EXCLUDE_FROM_ORDERING), "other", "lymphoid"),
    )
    return s


def score_block(df: pd.DataFrame, s: pd.DataFrame, dataset: str, source: str,
                min_arm: int, top_pct: float) -> dict:
    sub = df[(df.dataset == dataset) & (df.source == source)].copy()
    ss = s[(s.dataset == dataset) & (s.source == source)].copy()
    rel = sub[sub.n_cells_pert.combine(sub.n_cells_ctrl, min) >= min_arm]
    relc = ss[ss.min_arm >= min_arm]
    n_ct = relc.cell_type.nunique()

    core = rel[rel.tf.isin(CORE)]
    irf1 = rel[rel.tf == "IRF1"]
    top_rank = max(1, int(round(top_pct / 100.0 * sub.n_regulons.iloc[0])))

    myel = relc[relc.compartment == "myeloid"].isgf3_mean_delta
    lymph = relc[relc.compartment == "lymphoid"].isgf3_mean_delta

    out = {
        "dataset": dataset,
        "source": source,
        "n_cell_types_scored": int(n_ct),
        "min_arm_threshold": int(min_arm),
        "direction_core_up_frac": float((core.delta > 0).mean()) if len(core) else float("nan"),
        "direction_core_up_all_celltypes": bool((core.delta > 0).all()) if len(core) else False,
        "direction_irf1_up_frac": float((irf1.delta > 0).mean()) if len(irf1) else float("nan"),
        "rank_core_in_top_pct_frac": float((core["rank"] <= top_rank).mean()) if len(core) else float("nan"),
        "rank_core_median": float(core["rank"].median()) if len(core) else float("nan"),
        "top_rank_cutoff": int(top_rank),
        "isgf3_myeloid_median": float(myel.median()) if len(myel) else float("nan"),
        "isgf3_lymphoid_median": float(lymph.median()) if len(lymph) else float("nan"),
        "ordering_myeloid_gt_lymphoid_median": bool(myel.median() > lymph.median()) if len(myel) and len(lymph) else False,
        "ordering_all_myeloid_gt_all_lymphoid": bool(myel.min() > lymph.max()) if len(myel) and len(lymph) else False,
        "lymphoid_all_positive": bool((lymph > 0).all()) if len(lymph) else False,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parse-tensors", required=True)
    ap.add_argument("--kang-tensors", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cytokine", default="IFN-beta")
    ap.add_argument("--min-arm", type=int, default=150,
                    help="cell types with fewer cells than this in either arm are reported but not scored")
    ap.add_argument("--top-pct", type=float, default=5.0)
    ap.add_argument("--core-tfs", default=None,
                    help="comma-separated regulons REQUIRED to be up (default STAT1,STAT2,IRF9,IRF7)")
    ap.add_argument("--optional-tfs", default=None,
                    help="comma-separated regulons reported but not required (default IRF1)")
    ap.add_argument("--magnitude-tfs", default=None,
                    help="comma-separated regulons averaged for the magnitude-ordering score "
                         "(default STAT1,STAT2,IRF9)")
    ap.add_argument("--parse-label", default="Parse")
    ap.add_argument("--external-label", default="Kang")
    ap.add_argument("--label", default="",
                    help="prefix for the output filenames, e.g. 'gse178429_'")
    args = ap.parse_args()

    global CORE, OPTIONAL, ALL_TF, ISGF3
    if args.core_tfs:
        CORE = [t.strip() for t in args.core_tfs.split(",") if t.strip()]
    if args.optional_tfs:
        OPTIONAL = [t.strip() for t in args.optional_tfs.split(",") if t.strip()]
    if args.magnitude_tfs:
        ISGF3 = [t.strip() for t in args.magnitude_tfs.split(",") if t.strip()]
    ALL_TF = CORE + [t for t in OPTIONAL if t not in CORE]
    print(f"[rubric] required-up: {CORE}")
    print(f"[rubric] reported:    {OPTIONAL}")
    print(f"[rubric] magnitude:   {ISGF3}")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    P = load(Path(args.parse_tensors), args.cytokine)
    K = load(Path(args.kang_tensors), None)
    print(f"[load] Parse cytokine={P['cytokine']} cell_types={len(P['cell_types'])}")
    print(f"[load] Kang  cytokine={K['cytokine']} cell_types={len(K['cell_types'])}")

    PL, XL = args.parse_label, args.external_label
    df = pd.concat(
        [rank_rows(P, "real", PL), rank_rows(P, "pred", PL),
         rank_rows(K, "real", XL), rank_rows(K, "pred", XL)],
        ignore_index=True,
    )
    df.to_csv(out / (args.label + "isg_biology_per_celltype.csv"), index=False)
    s = isgf3_score(df)
    s.to_csv(out / (args.label + "isg_biology_isgf3_score.csv"), index=False)

    summary = [score_block(df, s, d, src, args.min_arm, args.top_pct)
               for d in (PL, XL) for src in ("observed", "predicted")]
    pd.DataFrame(summary).to_csv(out / (args.label + "isg_biology_summary.csv"), index=False)
    (out / (args.label + "isg_biology_summary.json")).write_text(json.dumps(summary, indent=2) + "\n")

    # ---- agreement between predicted and observed ISGF3 magnitude ordering
    agree = {}
    for d in (PL, XL):
        o = s[(s.dataset == d) & (s.source == "observed")].set_index("cell_type")
        p = s[(s.dataset == d) & (s.source == "predicted")].set_index("cell_type")
        common = [c for c in o.index if c in p.index]
        rel = [c for c in common if o.loc[c, "min_arm"] >= args.min_arm]
        for tag, cs in (("all", common), ("scored", rel)):
            if len(cs) >= 3:
                rho, pv = spearmanr(o.loc[cs, "isgf3_mean_delta"], p.loc[cs, "isgf3_mean_delta"])
                agree[f"{d}_{tag}_spearman_isgf3_magnitude"] = float(rho)
                agree[f"{d}_{tag}_spearman_p"] = float(pv)
                agree[f"{d}_{tag}_n"] = len(cs)
    (out / (args.label + "isg_biology_agreement.json")).write_text(json.dumps(agree, indent=2) + "\n")

    # ------------------------------------------------------------------ figure
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6,
        "ytick.labelsize": 6, "legend.fontsize": 6, "font.size": 8,
        "axes.titlelocation": "left", "savefig.bbox": "tight",
    })
    fig = plt.figure(figsize=(9.0, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.55, 1.0, 0.95], hspace=0.78, wspace=0.46)

    def heat(ax, dataset, source, title):
        sub = df[(df.dataset == dataset) & (df.source == source)]
        cts = (s[(s.dataset == dataset) & (s.source == "observed")]
               .sort_values("isgf3_mean_delta", ascending=False).cell_type.tolist())
        cts = [c for c in cts if c in set(sub.cell_type)]
        M = np.full((len(cts), len(ALL_TF)), np.nan)
        for i, ct in enumerate(cts):
            for j, t in enumerate(ALL_TF):
                row = sub[(sub.cell_type == ct) & (sub.tf == t)]
                if len(row):
                    M[i, j] = row["rank"].iloc[0]
        im = ax.imshow(np.log10(M), cmap="viridis_r", aspect="auto",
                       vmin=0, vmax=np.log10(666))
        for i in range(len(cts)):
            for j in range(len(ALL_TF)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=5.3,
                            color="white" if M[i, j] > 60 else "black")
        ax.set_xticks(range(len(ALL_TF)))
        ax.set_xticklabels(ALL_TF, fontsize=6, rotation=0)
        ax.set_yticks(range(len(cts)))
        lbl = []
        for c in cts:
            ma = s[(s.dataset == dataset) & (s.source == source) & (s.cell_type == c)].min_arm
            flag = "*" if len(ma) and ma.iloc[0] < args.min_arm else ""
            lbl.append(c + flag)
        ax.set_yticklabels(lbl, fontsize=5.6)
        ax.set_title(title)
        return im

    ax1 = fig.add_subplot(gs[0, 0]); heat(ax1, PL, "observed", f"{PL} {args.cytokine}, OBSERVED \u2014 rank of 666")
    ax2 = fig.add_subplot(gs[0, 1]); im = heat(ax2, PL, "predicted", f"{PL} {args.cytokine}, PREDICTED \u2014 rank of 666")
    cb = fig.colorbar(im, ax=[ax1, ax2], fraction=0.025, pad=0.02)
    cb.set_label("log$_{10}$ rank (1 = most up-regulated)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)

    ax3 = fig.add_subplot(gs[1, 0]); heat(ax3, XL, "observed", f"{XL} {args.cytokine}, OBSERVED \u2014 rank of 666")
    ax4 = fig.add_subplot(gs[1, 1]); heat(ax4, XL, "predicted", f"{XL} {args.cytokine}, PREDICTED \u2014 rank of 666")

    axp_parse = fig.add_subplot(gs[2, 0])
    axp_kang = fig.add_subplot(gs[2, 1])
    for dset, axp in ((PL, axp_parse), (XL, axp_kang)):
        o = s[(s.dataset == dset) & (s.source == "observed")].set_index("cell_type")
        p = s[(s.dataset == dset) & (s.source == "predicted")].set_index("cell_type")
        cts = o.sort_values("isgf3_mean_delta", ascending=False).index.tolist()
        x = np.arange(len(cts)); w = 0.38
        axp.bar(x - w / 2, o.loc[cts, "isgf3_mean_delta"], w, color=GREY, label="observed")
        axp.bar(x + w / 2, p.loc[cts, "isgf3_mean_delta"], w, color=BLUE, label="predicted")
        for i, ctn in enumerate(cts):
            if ctn in MYELOID:
                axp.axvspan(i - 0.5, i + 0.5, color=ORANGE, alpha=0.10, lw=0)
        axp.axhline(0, color="black", lw=0.7)
        axp.set_xticks(x)
        axp.set_xticklabels([c + ("*" if o.loc[c, "min_arm"] < args.min_arm else "") for c in cts],
                            rotation=55, ha="right", fontsize=5.6)
        axp.set_ylabel("magnitude mean \u0394\n(" + ", ".join(ISGF3) + ")", fontsize=6.5)
        axp.set_title(f"{dset}: magnitude ordering (myeloid shaded)")
        axp.legend(frameon=False, fontsize=6, loc="upper right")

    # label only the data panels; the colorbar has its own axes and must be skipped
    for letter, a in zip("abcdef", [ax1, ax2, ax3, ax4, axp_parse, axp_kang]):
        a.text(-0.12, 1.14, letter, transform=a.transAxes, fontsize=10, fontweight="bold",
               va="top", ha="right")
    fig.savefig(out / (args.label + "cxp_isg_biology_check.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out / 'cxp_isg_biology_check.png'}")

    # ------------------------------------------------------------------ report
    pd.set_option("display.width", 200)
    for dset in (PL, XL):
        print(f"\n################ {dset}  (* = fewer than {args.min_arm} cells in one arm; reported, not scored)")
        piv = (df[df.dataset == dset]
               .pivot_table(index=["cell_type"], columns=["source", "tf"], values="rank")
               .reindex(columns=pd.MultiIndex.from_product([["observed", "predicted"], ALL_TF])))
        print(piv.to_string())
    print("\n################ SUMMARY")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\n################ AGREEMENT (Spearman of ISGF3 magnitude, observed vs predicted)")
    print(json.dumps(agree, indent=2))


if __name__ == "__main__":
    main()
