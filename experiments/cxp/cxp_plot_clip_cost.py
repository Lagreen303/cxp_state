#!/usr/bin/env python3
"""What the [0, 14] output clip costs on a signed latent, measured on two
independent external datasets.

``src/state/_cli/_tx/_infer.py`` clips its predictions to [0, 14] in place
(``clip_array``) whenever ``output_space in {"gene", "all"}``.  For a signed
fusion latent that sets every negative coordinate to exactly zero before the
frozen decoder sees it.  This script contrasts the clipped and the signed
prediction for the same checkpoint on Kang (IFN-beta) and GSE178429
(IFN-gamma).

Reads only files under the run directory:
  <run>/kang_external_oldrelu/posthoc/pathway_delta_metrics/     clipped
  <run>/kang_external_best.ckpt/pathway_delta_metrics/           signed
  <run>/gse178429_external_oldrelu/pathway_delta_metrics/        clipped
  <run>/gse178429_external_best.ckpt/pathway_delta_metrics/      signed
plus the latent-signedness census passed on the command line.

Writes <run>/figures/cxp_output_clip_cost.png and the table behind it.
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

BLUE = "#1f6fb4"
ORANGE = "#c1611f"
GREY = "#8c8c8c"


def style() -> None:
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "font.size": 8,
            "axes.titlelocation": "left",
            "axes.titleweight": "normal",
            "savefig.bbox": "tight",
        }
    )


def panel_letter(ax, letter: str) -> None:
    ax.text(-0.08, 1.12, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="top", ha="right")


def load(pdir: Path) -> pd.DataFrame:
    ct = pd.read_csv(pdir / "pathway_delta_metrics_per_celltype.csv")
    sg = pd.read_csv(pdir / "sign_concordance" / "sign_concordance_per_pert.csv")
    df = ct.merge(sg[["cell_type", "sign_agree_top10pct"]], on="cell_type", how="left")
    df["l2_ratio"] = df.pred_delta_l2_mean / df.real_delta_l2_mean
    return df[["cell_type", "n_cells_ctrl", "pearson_delta_mean",
               "sign_agree_top10pct", "l2_ratio"]]


def paired(ax, df: pd.DataFrame, col: str, title: str, xlabel: str) -> None:
    """Horizontal paired bars, clipped vs signed, one row per cell type."""
    d = df.sort_values(f"{col}_signed")
    y = np.arange(len(d))
    h = 0.38
    ax.barh(y + h / 2, d[f"{col}_signed"], h, color=BLUE, label="signed (fixed)")
    ax.barh(y - h / 2, d[f"{col}_clipped"], h, color=ORANGE, label="clipped to [0, 14]")
    ax.set_yticks(y)
    ax.set_yticklabels(d.cell_type, fontsize=6)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.margins(y=0.03)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--signedness-json", required=True,
                    help="JSON census of min/max/frac_neg/frac_zero per array")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    run = Path(args.run_dir)
    out = Path(args.outdir) if args.outdir else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()

    pairs = {
        "Kang IFN-beta": (run / "kang_external_oldrelu/posthoc/pathway_delta_metrics",
                          run / "kang_external_best.ckpt/pathway_delta_metrics"),
        "GSE178429 IFN-gamma": (run / "gse178429_external_oldrelu/pathway_delta_metrics",
                                run / "gse178429_external_best.ckpt/pathway_delta_metrics"),
    }
    tables = {}
    for name, (cdir, sdir) in pairs.items():
        cl = load(cdir).add_suffix("_clipped").rename(columns={"cell_type_clipped": "cell_type"})
        sn = load(sdir).add_suffix("_signed").rename(columns={"cell_type_signed": "cell_type"})
        t = cl.merge(sn, on="cell_type")
        t["dataset"] = name
        tables[name] = t

    allt = pd.concat(tables.values(), ignore_index=True)
    allt.to_csv(out / "cxp_output_clip_cost.csv", index=False)

    cen = json.loads(Path(args.signedness_json).read_text())

    fig = plt.figure(figsize=(7.6, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.72, wspace=0.42)

    # (a) latent census -----------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    keys = list(cen.keys())
    x = np.arange(len(keys))
    w = 0.38
    ax.bar(x - w / 2, [100 * cen[k]["frac_neg"] for k in keys], w,
           color=BLUE, label="negative")
    ax.bar(x + w / 2, [100 * cen[k]["frac_zero"] for k in keys], w,
           color=ORANGE, label="exactly zero")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("GSE178429", "GSE").replace(" ", "\n", 1) for k in keys],
                       fontsize=6, rotation=30, ha="right")
    ax.set_ylabel("% of latent coordinates")
    ax.set_title("The clip turns the negative half\ninto exact zeros")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=6, loc="upper center", ncol=2,
              handlelength=1.1, handletextpad=0.5)

    # (b) Kang pearson ------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    paired(ax, tables["Kang IFN-beta"], "pearson_delta_mean",
           "Kang IFN-beta", "pearson_delta")
    ax.legend(frameon=False, fontsize=6, loc="lower right",
              handlelength=1.1, handletextpad=0.5)

    # (c) GSE178429 pearson -------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    paired(ax, tables["GSE178429 IFN-gamma"], "pearson_delta_mean",
           "GSE178429 IFN-gamma", "pearson_delta")

    # (d) summary over both -------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    names = list(pairs.keys())
    metrics = [("pearson_delta_mean", "pearson\ndelta"),
               ("sign_agree_top10pct", "sign agree\ntop 10%"),
               ("l2_ratio", "pred/real\n\u2016\u0394\u2016\u2082")]
    # leave a gap between the two dataset groups so the tick labels do not collide
    x = np.concatenate([np.arange(len(metrics)) + g * (len(metrics) + 0.9)
                        for g in range(len(names))])
    w = 0.38
    cl_v, sn_v, labs = [], [], []
    for nm in names:
        t = tables[nm]
        for col, lab in metrics:
            cl_v.append(float(t[f"{col}_clipped"].mean()))
            sn_v.append(float(t[f"{col}_signed"].mean()))
            labs.append(lab)
    ax.bar(x - w / 2, cl_v, w, color=ORANGE, label="clipped")
    ax.bar(x + w / 2, sn_v, w, color=BLUE, label="signed")
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=6, rotation=30, ha="right")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_title("Mean over all cell types,\nboth datasets")
    ax.set_ylabel("value")
    for xi, v in zip(x + w / 2, sn_v):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.6)
    ax.axvline(len(metrics) - 0.05 + 0.9 / 2 - 0.45, color=GREY, lw=0.7, ls=":")
    ax.text(0.20, 1.03, names[0].split()[0], transform=ax.transAxes,
            fontsize=6.5, color=GREY, ha="center")
    ax.text(0.80, 1.03, names[1].split()[0], transform=ax.transAxes,
            fontsize=6.5, color=GREY, ha="center")
    ax.legend(frameon=False, fontsize=6, loc="upper left",
              handlelength=1.1, handletextpad=0.5)

    for L, a in zip("abcd", fig.axes):
        panel_letter(a, L)
    fig.savefig(out / "cxp_output_clip_cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out / 'cxp_output_clip_cost.png'}")
    print(allt.round(4).to_string(index=False))
    for nm, t in tables.items():
        print(f"[{nm}] pearson clipped {t.pearson_delta_mean_clipped.mean():.4f} "
              f"-> signed {t.pearson_delta_mean_signed.mean():.4f} | "
              f"l2ratio {t.l2_ratio_clipped.mean():.4f} -> {t.l2_ratio_signed.mean():.4f}")


if __name__ == "__main__":
    main()
