#!/usr/bin/env python3
"""Regenerate the three evaluation figures for the CxP no-ReLU arm.

Reads only files that live under the run directory, so it is reproducible:
  <run>/eval_best.ckpt/pathway_delta_metrics/          internal metrics + sign concordance
  <run>/kang_external_best.ckpt/pathway_delta_metrics/ Kang external metrics + sign concordance

Writes:
  <run>/figures/cxp_norelu_internal_validation.png
  <run>/figures/cxp_direction_concordance.png
  <run>/figures/cxp_kang_external_validation.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

BLUE = "#1f6fb4"
DARKBLUE = "#1f4e79"
ORANGE = "#c1611f"
RED = "#b03030"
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
    ax.text(
        -0.08, 1.12, letter, transform=ax.transAxes,
        fontsize=10, fontweight="bold", va="top", ha="right",
    )


def thousands(v, _p):
    return f"{v:,.0f}".replace(",", "")


def fig_internal(pp: pd.DataFrame, ct: pd.DataFrame, out: Path) -> None:
    order = ct.sort_values("pearson_delta_mean", ascending=True).cell_type.tolist()
    fig = plt.figure(figsize=(7.4, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.55, wspace=0.32)

    ax = fig.add_subplot(gs[0, :])
    data = [pp.loc[pp.cell_type == c, "pearson_delta"].to_numpy() for c in order]
    bp = ax.boxplot(data, vert=False, widths=0.62, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.0))
    for b in bp["boxes"]:
        b.set(facecolor="#9ec9e8", edgecolor="#2b6fa8", lw=0.6)
    for i, c in enumerate(order):
        y = np.full(len(data[i]), i + 1) + np.random.default_rng(i).uniform(-0.17, 0.17, len(data[i]))
        ax.plot(data[i], y, "o", ms=1.3, color=DARKBLUE, alpha=0.35, zorder=3)
    ax.axvline(0, color=RED, lw=0.8, ls="--")
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels(
        [f"{c}  (n={int(ct.loc[ct.cell_type == c, 'n_cells_ctrl'].iloc[0]):,})" for c in order],
        fontsize=6,
    )
    ax.set_xlabel("pearson_delta  (predicted vs observed pathway shift, 666 pathways)")
    lo, hi = ct.pearson_delta_mean.min(), ct.pearson_delta_mean.max()
    ax.set_title(f"Pathway-space accuracy spans {lo:.2f}\u2013{hi:.2f} across held-out-donor cell types")
    ax.set_xlim(-0.75, 1.0)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(ct.n_cells_ctrl, ct.pearson_delta_mean, "o", ms=5, color=BLUE)
    r = pearsonr(np.log10(ct.n_cells_ctrl), ct.pearson_delta_mean)[0]
    sl, ic = np.polyfit(np.log10(ct.n_cells_ctrl), ct.pearson_delta_mean, 1)
    xs = np.logspace(np.log10(ct.n_cells_ctrl.min()), np.log10(ct.n_cells_ctrl.max()), 50)
    ax.plot(xs, sl * np.log10(xs) + ic, "-", lw=1.0, color=GREY)
    ax.set_xscale("log")
    ax.set_xlabel("control (PBS) cells in cell type")
    ax.set_ylabel("mean pearson_delta")
    ax.set_title("Explained by control-cell count")
    ax.text(0.04, 0.93, f"r = {r:.3f}  (log scale)", transform=ax.transAxes, fontsize=6.5, va="top")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(thousands))

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(ct.real_delta_l2_mean, ct.pred_delta_l2_mean, "o", ms=5, color=ORANGE)
    ratio = (ct.pred_delta_l2_mean / ct.real_delta_l2_mean).mean()
    lim = [0, float(ct.real_delta_l2_mean.max()) * 1.08]
    ax.plot(lim, lim, "-", lw=0.8, color=GREY)
    ax.plot(lim, [ratio * x for x in lim], "--", lw=1.0, color=ORANGE)
    ax.text(lim[1] * 0.70, lim[1] * 0.74, "y = x", fontsize=6.5, color="#555", rotation=38)
    ax.text(lim[1] * 0.76, lim[1] * ratio * 0.72, f"y = {ratio:.2f}x", fontsize=6.5, color=ORANGE, rotation=22)
    ax.set_xlim(0, lim[1]); ax.set_ylim(0, lim[1])
    ax.set_xlabel("observed shift magnitude  \u2016\u0394\u2016\u2082")
    ax.set_ylabel("predicted  \u2016\u0394\u2016\u2082")
    ax.set_title(f"Shifts under-predicted ~{1/ratio:.1f}-fold")

    for L, a in zip("abc", fig.axes):
        panel_letter(a, L)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def fig_concordance(sg: pd.DataFrame, tensors: Path, out: Path) -> None:
    z = np.load(tensors, allow_pickle=True)
    DR = z["real_delta"].astype(np.float64)
    DP = z["pred_delta"].astype(np.float64)
    cell_types = [str(x) for x in z["cell_types"]]
    n_ctrl = z["n_ctrl"]

    matched, mismatched_all, ranks = [], [], []
    for i in range(len(cell_types)):
        ok = np.isfinite(DR[i]).all(1) & np.isfinite(DP[i]).all(1)
        R, P = DR[i][ok], DP[i][ok]
        Rc = R - R.mean(1, keepdims=True); Pc = P - P.mean(1, keepdims=True)
        Rn = Rc / np.linalg.norm(Rc, axis=1, keepdims=True)
        Pn = Pc / np.linalg.norm(Pc, axis=1, keepdims=True)
        C = Rn @ Pn.T
        d = np.diag(C)
        off = C[~np.eye(C.shape[0], dtype=bool)].reshape(C.shape[0], -1)
        matched.append(d)
        mismatched_all.append(C[~np.eye(C.shape[0], dtype=bool)])
        ranks.append((off >= d[:, None]).sum(1) + 1)
    matched = np.concatenate(matched)
    mismatched_all = np.concatenate(mismatched_all)
    ranks = np.concatenate(ranks)
    n_cand = int(np.max(ranks))

    sgct = sg.groupby("cell_type")[["sign_agree_top10pct"]].mean()
    sgct["n_ctrl"] = [int(n_ctrl[cell_types.index(c)]) for c in sgct.index]

    fracs = [1, 5, 10, 25, 50, 100]
    ys = [sg[f"sign_agree_top{f}pct"].mean() for f in fracs]

    fig = plt.figure(figsize=(7.4, 5.2))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(fracs, ys, "-o", lw=1.4, ms=5, color=BLUE)
    ax.axhline(0.5, color=RED, lw=0.9, ls="--")
    ax.text(1.2, 0.512, "chance (50%)", color=RED, fontsize=6.5)
    for x, y in zip(fracs, ys):
        if x in (1, 100):
            ax.annotate(f"{y:.1%}", (x, y), textcoords="offset points", xytext=(4, 5), fontsize=6.5)
    ax.set_xscale("log"); ax.set_xticks(fracs); ax.set_xticklabels([f"{x}%" for x in fracs])
    ax.set_ylim(0.45, max(ys) + 0.06)
    ax.set_xlabel("pathways kept, ranked by |observed shift|")
    ax.set_ylabel("sign agreement")
    ax.set_title("Direction is right for the pathways\nthat actually move")

    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(-0.8, 1.0, 60)
    ax.hist(mismatched_all, bins=bins, density=True, color=GREY, alpha=0.65, label="mismatched cytokine")
    ax.hist(matched, bins=bins, density=True, histtype="step", lw=1.5, color=BLUE, label="matched cytokine")
    ax.axvline(0, color=RED, lw=0.8, ls="--")
    ax.set_xlabel("pearson_delta"); ax.set_ylabel("density")
    ax.set_title(f"Matched {matched.mean():.3f} vs mismatched {mismatched_all.mean():.3f}")
    ax.legend(frameon=False, fontsize=6, loc="upper left")

    ax = fig.add_subplot(gs[1, 0])
    ks = np.arange(1, n_cand + 1)
    obs = [(ranks <= k).mean() for k in ks]
    ax.plot(ks, obs, "-", lw=1.6, color=BLUE)
    ax.plot(ks, ks / n_cand, "--", lw=1.0, color=RED)
    ax.text(n_cand * 0.51, 0.57, "chance", color=RED, fontsize=6.5, rotation=24)
    for k in (1, 5, 10):
        ax.plot([k], [(ranks <= k).mean()], "o", ms=4, color=DARKBLUE)
        ax.annotate(f"top-{k}: {(ranks <= k).mean():.1%}", (k, (ranks <= k).mean()),
                    textcoords="offset points", xytext=(7, -3), fontsize=6.5)
    ax.set_xlabel(f"rank cut-off k (of {n_cand} cytokines)")
    ax.set_ylabel("matched cytokine within top k")
    ax.set_title("Predicted response identifies\nwhich cytokine it came from")
    ax.set_xlim(0, n_cand); ax.set_ylim(0, 1.02)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(sgct.n_ctrl, sgct.sign_agree_top10pct, "o", ms=5, color=BLUE)
    ax.axhline(0.5, color=RED, lw=0.9, ls="--")
    offs = {"CD8 Memory": (-30, 6), "CD4 Memory": (-46, -9), "pDC": (6, -7),
            "Plasmablast": (7, 2), "ILC": (6, -8)}
    for cname, (dx, dy) in offs.items():
        if cname in sgct.index:
            ax.annotate(cname, (sgct.loc[cname, "n_ctrl"], sgct.loc[cname, "sign_agree_top10pct"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("control (PBS) cells in cell type")
    ax.set_ylabel("sign agreement, top 10%")
    ax.set_title("Collapses to chance below ~200\ncontrol cells")
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(thousands))
    ax.set_ylim(0.45, 0.90)

    for L, a in zip("abcd", fig.axes):
        panel_letter(a, L)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


def fig_kang(kp: pd.DataFrame, ks: pd.DataFrame, internal: dict, out: Path, min_n: int = 150,
             label: str = "Kang IFN-beta",
             count_title: str = "Failures are count-limited",
             summary_title: str = "External generalisation holds,\nmagnitude does not") -> None:
    k = kp.merge(ks[["cell_type", "sign_agree_top10pct"]], on="cell_type")
    k["min_n"] = k[["n_cells_pert", "n_cells_ctrl"]].min(axis=1)
    k["l2_ratio"] = k.pred_delta_l2 / k.real_delta_l2
    k = k.sort_values("pearson_delta")
    sel = k.min_n >= min_n

    fig = plt.figure(figsize=(7.4, 2.9))
    gs = fig.add_gridspec(1, 3, wspace=0.42)

    ax = fig.add_subplot(gs[0, 0])
    cols = [BLUE if m >= min_n else RED for m in k.min_n]
    ax.barh(range(len(k)), k.pearson_delta, color=cols, height=0.68)
    ax.set_yticks(range(len(k)))
    ax.set_yticklabels([f"{c}  ({int(m)})" for c, m in zip(k.cell_type, k.min_n)], fontsize=6)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("pearson_delta")
    ax.set_title(label)
    ax.text(0.40, 0.14, f"\u2265{min_n} cells\nboth arms", color=BLUE, fontsize=6, transform=ax.transAxes)
    ax.text(0.40, 0.02, "fewer", color=RED, fontsize=6, transform=ax.transAxes)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(k.min_n, k.pearson_delta, "o", ms=5, color=BLUE)
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(min_n, color=RED, lw=0.9, ls="--")
    ax.text(min_n * 1.1, k.pearson_delta.min() * 0.75, f"{min_n} cells", color=RED, fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("cells in the smaller arm")
    ax.set_ylabel("pearson_delta")
    ax.set_title(count_title)
    ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(thousands))

    ax = fig.add_subplot(gs[0, 2])
    ext = [k[sel].pearson_delta.mean(), k[sel].sign_agree_top10pct.mean(), k[sel].l2_ratio.mean()]
    intl = [internal["pearson"], internal["sign10"], internal["l2"]]
    x = np.arange(3); w = 0.36
    ax.bar(x - w / 2, intl, w, color=GREY, label=f"internal (Parse, {internal['n_ct']} cts)")
    ax.bar(x + w / 2, ext, w, color=BLUE, label=f"{label} ({int(sel.sum())} cts)")
    for xi, v in zip(x - w / 2, intl):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=6)
    for xi, v in zip(x + w / 2, ext):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["pearson\ndelta", "sign agree\ntop 10%", "pred/real\n\u2016\u0394\u2016\u2082"], fontsize=6.5)
    ax.set_ylim(0, 1.05)
    ax.set_title(summary_title)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", bbox_to_anchor=(1.02, 1.03),
              handlelength=1.1, handletextpad=0.5)

    for L, a in zip("abc", fig.axes):
        panel_letter(a, L)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")
    print(k[["cell_type", "min_n", "pearson_delta", "sign_agree_top10pct", "l2_ratio"]].round(4).to_string(index=False))
    print(f"[{label}] >={min_n} both arms (n={int(sel.sum())}): pearson {k[sel].pearson_delta.mean():.4f} "
          f"sign10 {k[sel].sign_agree_top10pct.mean():.4f} l2ratio {k[sel].l2_ratio.mean():.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--internal-subdir", default="eval_best.ckpt/pathway_delta_metrics")
    ap.add_argument("--kang-subdir", default="kang_external_best.ckpt/pathway_delta_metrics")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--external-label", default="Kang IFN-beta",
                    help="axis/legend label for the external dataset panel")
    ap.add_argument("--external-figname", default="cxp_kang_external_validation.png")
    ap.add_argument("--count-title", default="Failures are count-limited")
    ap.add_argument("--summary-title",
                    default="External generalisation holds,\nmagnitude does not")
    ap.add_argument("--only", choices=("all", "internal", "external"), default="all",
                    help="internal: the two Parse figures; external: only the external panel")
    args = ap.parse_args()

    run = Path(args.run_dir)
    I = run / args.internal_subdir
    K = run / args.kang_subdir
    out = Path(args.outdir) if args.outdir else run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    style()

    pp = pd.read_csv(I / "pathway_delta_metrics_per_pert.csv")
    ct = pd.read_csv(I / "pathway_delta_metrics_per_celltype.csv")
    sg = pd.read_csv(I / "sign_concordance" / "sign_concordance_per_pert.csv")

    if args.only in ("all", "internal"):
        fig_internal(pp, ct, out / "cxp_norelu_internal_validation.png")
        fig_concordance(sg, I / "sign_concordance" / "delta_tensors.npz",
                        out / "cxp_direction_concordance.png")

    internal = {
        "pearson": float(pp.pearson_delta.mean()),
        "sign10": float(sg.sign_agree_top10pct.mean()),
        "l2": float((ct.pred_delta_l2_mean / ct.real_delta_l2_mean).mean()),
        "n_ct": int(ct.shape[0]),
    }
    if args.only in ("all", "external"):
        kp = pd.read_csv(K / "pathway_delta_metrics_per_pert.csv")
        ks = pd.read_csv(K / "sign_concordance" / "sign_concordance_per_pert.csv")
        fig_kang(kp, ks, internal, out / args.external_figname,
                 label=args.external_label,
                 count_title=args.count_title,
                 summary_title=args.summary_title.replace("\\n", "\n"))

    print(f"[internal] pearson {internal['pearson']:.4f}  sign10 {internal['sign10']:.4f}  "
          f"l2ratio {internal['l2']:.4f}  spearman(n_ctrl,pearson)="
          f"{spearmanr(ct.n_cells_ctrl, ct.pearson_delta_mean)[0]:.4f}")


if __name__ == "__main__":
    main()
