#!/usr/bin/env python3
"""Interferon-stimulated-gene biology check in GENE space.

Gene-space analogue of cxp_isg_biology_check.py. That script tests five CollecTRI
TF regulons; this one drops the regulon layer and tests the ISGs themselves, which
is the appropriate test when the model's output is a 2,000-HVG expression vector
and regulon aggregation is unreliable at ~13% member coverage.

Reads the delta tensors written by cxp_sign_concordance.py (real_delta, pred_delta,
cell_types, cytokines, pathways=feature names, n_cells, n_ctrl) and, for one
cytokine, establishes each pattern in the OBSERVED delta before the predicted one:

  coverage   which module genes exist in the feature space at all
  direction  module genes up, per gene and as a module mean, per cell type
  rank       module genes inside the top --top-pct of all features
  magnitude  myeloid over lymphoid module-mean delta
  agreement  Spearman of module-mean delta across cell types, observed vs predicted

Cell types with fewer than --min-arm cells in either arm are reported but not scored.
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

# Canonical type-I interferon-stimulated genes: the ISGF3-driven core plus the
# classic antiviral effectors used as an IFN-alpha/beta readout.
TYPE1 = ["ISG15", "IFI6", "IFI44L", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "IFIT1",
         "IFIT3", "RSAD2", "LY6E", "BST2", "XAF1", "HERC5", "EPSTI1", "STAT1", "IRF7"]
# Canonical type-II (IFN-gamma) genes: GAF/GAS-driven, IRF1 and the antigen-
# presentation and chemokine arms that distinguish type II from type I.
TYPE2 = ["GBP1", "GBP2", "GBP4", "GBP5", "CXCL9", "CXCL10", "CXCL11", "IDO1", "STAT1",
         "IRF1", "SOCS1", "CIITA", "TAP1", "PSMB9", "WARS1", "BATF2", "ANKRD22"]
MODULES = {"type1": TYPE1, "type2": TYPE2}

MYELOID = {"CD14 Mono", "CD16 Mono", "cDC", "pDC"}

BLUE, ORANGE, RED, GREY = "#1f6fb4", "#c1611f", "#b03030", "#8c8c8c"


def style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "font.size": 8,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "savefig.bbox": "tight",
    })


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.08, 1.12, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="right")


def load_tensors(npz_path: Path, cytokine: str) -> dict:
    z = np.load(npz_path, allow_pickle=True)
    feats = np.array([str(x) for x in z["pathways"]])
    cts = [str(x) for x in z["cell_types"]]
    cys = [str(x) for x in z["cytokines"]]
    if cytokine not in cys:
        raise SystemExit(f"cytokine {cytokine!r} not in tensor; available: {cys[:12]} ...")
    j = cys.index(cytokine)
    return {
        "real": z["real_delta"][:, j, :].astype(np.float64),
        "pred": z["pred_delta"][:, j, :].astype(np.float64),
        "features": feats,
        "cell_types": cts,
        "n_cells": z["n_cells"][:, j],
        "n_ctrl": z["n_ctrl"],
    }


def build_rows(d: dict, module: list[str]) -> pd.DataFrame:
    """One row per (cell_type, gene, source) with the delta and its rank."""
    feats = d["features"]
    idx = {g: i for i, g in enumerate(feats)}
    present = [g for g in module if g in idx]
    rows = []
    for src in ("real", "pred"):
        M = d[src]
        for i, ct in enumerate(d["cell_types"]):
            v = M[i]
            if not np.isfinite(v).all():
                continue
            # rank 1 = largest increase, over every feature in the space
            order = np.argsort(-v)
            rank_of = np.empty(len(v), dtype=np.int64)
            rank_of[order] = np.arange(1, len(v) + 1)
            for g in present:
                k = idx[g]
                rows.append({
                    "cell_type": ct,
                    "source": "observed" if src == "real" else "predicted",
                    "gene": g,
                    "delta": float(v[k]),
                    "rank": int(rank_of[k]),
                    "n_cells_pert": int(d["n_cells"][i]),
                    "n_cells_ctrl": int(d["n_ctrl"][i]),
                })
    return pd.DataFrame(rows), present


def score_block(df: pd.DataFrame, src: str, min_arm: int, top_pct: float, n_feat: int) -> dict:
    s = df[df.source == src].copy()
    s["min_arm"] = s[["n_cells_pert", "n_cells_ctrl"]].min(axis=1)
    sc = s[s.min_arm >= min_arm]
    top_rank = max(1, int(round(n_feat * top_pct / 100.0)))
    mod = (sc.groupby("cell_type", as_index=False)
             .agg(module_mean=("delta", "mean"), min_arm=("min_arm", "first")))
    mod["compartment"] = np.where(mod.cell_type.isin(MYELOID), "myeloid", "lymphoid")
    mye = mod.loc[mod.compartment == "myeloid", "module_mean"]
    lym = mod.loc[mod.compartment == "lymphoid", "module_mean"]
    return {
        "source": src,
        "n_cell_types_scored": int(mod.shape[0]),
        "min_arm_threshold": min_arm,
        "n_module_genes_present": int(sc.gene.nunique()),
        "direction_gene_up_frac": float((sc.delta > 0).mean()) if len(sc) else float("nan"),
        "direction_module_mean_up_frac": float((mod.module_mean > 0).mean()) if len(mod) else float("nan"),
        "direction_module_mean_up_all_celltypes": bool((mod.module_mean > 0).all()) if len(mod) else False,
        "rank_in_top_pct_frac": float((sc["rank"] <= top_rank).mean()) if len(sc) else float("nan"),
        "rank_median": float(sc["rank"].median()) if len(sc) else float("nan"),
        "top_rank_cutoff": top_rank,
        "module_mean_myeloid_median": float(mye.median()) if len(mye) else float("nan"),
        "module_mean_lymphoid_median": float(lym.median()) if len(lym) else float("nan"),
        "ordering_myeloid_gt_lymphoid_median": bool(mye.median() > lym.median()) if len(mye) and len(lym) else False,
        "ordering_all_myeloid_gt_all_lymphoid": bool(len(mye) and len(lym) and mye.min() > lym.max()),
        "lymphoid_all_positive": bool((lym > 0).all()) if len(lym) else False,
    }, mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tensors", required=True, help="delta_tensors.npz from cxp_sign_concordance.py")
    ap.add_argument("--cytokine", required=True)
    ap.add_argument("--module", choices=sorted(MODULES), default=None,
                    help="built-in ISG module: type1 (IFN-alpha/beta) or type2 (IFN-gamma)")
    ap.add_argument("--genes", default=None, help="comma-separated module, overrides --module")
    ap.add_argument("--module-label", default=None)
    ap.add_argument("--dataset-label", default="Parse")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--label", default="", help="prefix for output filenames")
    ap.add_argument("--min-arm", type=int, default=150)
    ap.add_argument("--top-pct", type=float, default=5.0)
    args = ap.parse_args()

    if args.genes:
        module = [g.strip() for g in args.genes.split(",") if g.strip()]
        mlabel = args.module_label or "custom"
    elif args.module:
        module = MODULES[args.module]
        mlabel = args.module_label or ("type-I ISG" if args.module == "type1" else "type-II ISG")
    else:
        raise SystemExit("pass --module or --genes")

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    style()
    d = load_tensors(Path(args.tensors), args.cytokine)
    n_feat = len(d["features"])

    # ---- coverage gate --------------------------------------------------
    feats = set(d["features"])
    present = [g for g in module if g in feats]
    missing = [g for g in module if g not in feats]
    covdf = pd.DataFrame({"gene": module,
                          "in_feature_space": [g in feats for g in module]})
    covdf.to_csv(out / f"{args.label}isg_gene_module_coverage.csv", index=False)
    print(f"[coverage] module {mlabel}: {len(present)} of {len(module)} genes present "
          f"in the {n_feat}-feature space")
    print(f"[coverage] present: {present}")
    print(f"[coverage] MISSING: {missing if missing else 'none'}")
    if not present:
        raise SystemExit("no module genes present in the feature space; nothing to score")

    df, present = build_rows(d, module)
    df.to_csv(out / f"{args.label}isg_gene_biology_per_celltype.csv", index=False)

    obs_sum, obs_mod = score_block(df, "observed", args.min_arm, args.top_pct, n_feat)
    prd_sum, prd_mod = score_block(df, "predicted", args.min_arm, args.top_pct, n_feat)
    for s in (obs_sum, prd_sum):
        s["dataset"] = args.dataset_label; s["cytokine"] = args.cytokine
        s["module"] = mlabel; s["n_module_genes_requested"] = len(module)
        s["n_features"] = n_feat
    summ = pd.DataFrame([obs_sum, prd_sum])
    summ.to_csv(out / f"{args.label}isg_gene_biology_summary.csv", index=False)

    # ---- agreement ------------------------------------------------------
    merged = obs_mod.merge(prd_mod, on="cell_type", suffixes=("_obs", "_pred"))
    agree = {}
    if len(merged) >= 3:
        rho, p = spearmanr(merged.module_mean_obs, merged.module_mean_pred)
        agree = {"spearman_module_mean": float(rho), "p": float(p), "n": int(len(merged))}
    else:
        agree = {"spearman_module_mean": None, "p": None, "n": int(len(merged)),
                 "note": "fewer than 3 scored cell types"}
    # the same over every cell type, scored or not
    allo = (df[df.source == "observed"].groupby("cell_type", as_index=False).delta.mean()
            .rename(columns={"delta": "obs"}))
    allp = (df[df.source == "predicted"].groupby("cell_type", as_index=False).delta.mean()
            .rename(columns={"delta": "pred"}))
    alld = allo.merge(allp, on="cell_type")
    if len(alld) >= 3:
        rho2, p2 = spearmanr(alld.obs, alld.pred)
        agree.update({"spearman_module_mean_all_celltypes": float(rho2),
                      "p_all": float(p2), "n_all": int(len(alld))})
    agree["module_mean_shrinkage_pred_over_obs"] = (
        float(merged.module_mean_pred.median() / merged.module_mean_obs.median())
        if len(merged) and merged.module_mean_obs.median() != 0 else None)
    (out / f"{args.label}isg_gene_biology_agreement.json").write_text(json.dumps(agree, indent=2) + "\n")

    # ---- figure ---------------------------------------------------------
    piv = {src: (df[df.source == src].pivot(index="cell_type", columns="gene", values="rank")
                 .reindex(columns=present))
           for src in ("observed", "predicted")}
    fig = plt.figure(figsize=(7.8, 8.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.75, 1.0, 1.0], hspace=1.05, wspace=0.34)
    vmax = n_feat * 0.25

    def heat(ax, src, title):
        M = piv[src].to_numpy(dtype=float)
        im = ax.imshow(M, cmap="viridis_r", vmin=1, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(present))); ax.set_xticklabels(present, rotation=90, fontsize=5.5)
        ax.set_yticks(range(piv[src].shape[0])); ax.set_yticklabels(piv[src].index, fontsize=5.0)
        ax.tick_params(axis="y", pad=1)
        ax.set_title(title)
        return im

    ax1 = fig.add_subplot(gs[0, 0]); im = heat(ax1, "observed", f"{args.dataset_label} {args.cytokine}, OBSERVED \u2014 rank of {n_feat:,}")
    ax2 = fig.add_subplot(gs[0, 1]); heat(ax2, "predicted", f"{args.dataset_label} {args.cytokine}, PREDICTED \u2014 rank of {n_feat:,}")
    cb = fig.colorbar(im, ax=[ax1, ax2], fraction=0.02, pad=0.02)
    cb.set_label(f"rank (1 = largest increase; top {args.top_pct:.0f}% = {obs_sum['top_rank_cutoff']})", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)

    # module mean per cell type, observed vs predicted
    ax3 = fig.add_subplot(gs[1, :])
    o = df[df.source == "observed"].groupby("cell_type").delta.mean()
    p_ = df[df.source == "predicted"].groupby("cell_type").delta.mean()
    order = o.sort_values(ascending=False).index
    x = np.arange(len(order)); w = 0.38
    ax3.bar(x - w / 2, o.reindex(order), w, color=GREY, label="observed")
    ax3.bar(x + w / 2, p_.reindex(order), w, color=BLUE, label="predicted")
    for xi, ct in zip(x, order):
        if ct in MYELOID:
            ax3.axvspan(xi - 0.5, xi + 0.5, color=ORANGE, alpha=0.11, zorder=0)
    ax3.set_xticks(x); ax3.set_xticklabels(order, rotation=45, ha="right", fontsize=5.5)
    ax3.axhline(0, color="black", lw=0.7)
    ax3.set_ylabel(f"module mean \u0394\n({len(present)} {mlabel} genes)")
    ax3.set_title("Module amplitude per cell type (myeloid shaded)")
    ax3.legend(frameon=False, fontsize=6, loc="upper right")

    # agreement scatter
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.scatter(alld.obs, alld["pred"], s=26,
                c=[ORANGE if ct in MYELOID else BLUE for ct in alld.cell_type], lw=0)
    ax4.axhline(0, color="black", lw=0.6); ax4.axvline(0, color="black", lw=0.6)
    ax4.set_xlabel("observed module mean \u0394"); ax4.set_ylabel("predicted module mean \u0394")
    rtxt = (f"Spearman {agree.get('spearman_module_mean_all_celltypes'):.3f}"
            if agree.get("spearman_module_mean_all_celltypes") is not None else "Spearman n/a")
    ax4.set_title(f"Cross-cell-type agreement\n{rtxt} (n={agree.get('n_all', 0)})")

    # coverage panel
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    import textwrap as _tw
    miss_txt = _tw.fill(", ".join(missing), width=34) if missing else "none"
    txt = (f"module: {mlabel}\n"
           f"genes present: {len(present)} of {len(module)}\n"
           f"feature space: {n_feat:,}\n\n"
           f"missing:\n{miss_txt}")
    ax5.text(0.0, 1.0, txt, va="top", ha="left", fontsize=6.5, family="monospace")
    ax5.set_title("Module coverage")

    for L, a in zip("abcde", (ax1, ax2, ax3, ax4, ax5)):
        panel_letter(a, L)
    figpath = out / f"{args.label}isg_gene_biology_check.png"
    fig.savefig(figpath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[fig] {figpath}")
    print("\n################ SUMMARY")
    print(summ.to_string(index=False))
    print("\n################ AGREEMENT")
    print(json.dumps(agree, indent=2))
    print("\n################ PER CELL TYPE (module mean)")
    print(alld.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
