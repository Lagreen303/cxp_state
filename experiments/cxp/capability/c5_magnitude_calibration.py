#!/usr/bin/env python3
"""C5 - Per-cell-type / per-family magnitude calibration (PLAN.md G9) and signed-dose probe.

Calibration is magnitude-only; sign agreement is not recalibrated.
Leave-one-dataset-out over Parse, Kang, GSE178429.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

STATE_ROOT = Path("/iridisfs/ddnb/Luke/scFMs/cxp_state")
CX = Path("/iridisfs/ddnb/Luke/cellxpathway")
sys.path.insert(0, str(CX))
sys.path.insert(0, str(CX / "scripts" / "capability"))
sys.path.insert(0, str(STATE_ROOT / "src"))

from cellxpathway.eval.plots import plot_grouped_metric_bars, plot_small_multiples_scatter  # noqa: E402
from lib import (  # noqa: E402
    GATES,
    SCRATCH,
    cosine,
    family_of,
    load_delta_tensors,
    load_families,
    write_json,
)

DEFAULTS = {
    "parse": str(STATE_ROOT / "experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/pathway_delta_metrics/sign_concordance/delta_tensors.npz"),
    "kang": "/scratch/lag1e24/ext_full_v012/kang/sign/delta_tensors.npz",
    "gse178429": "/scratch/lag1e24/ext_full_v012/gse178429/sign/delta_tensors.npz",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parse", default=DEFAULTS["parse"])
    p.add_argument("--kang", default=DEFAULTS["kang"])
    p.add_argument("--gse178429", default=DEFAULTS["gse178429"])
    p.add_argument("--outdir", default=str(SCRATCH / "c5"))
    p.add_argument("--model-dir", default=str(STATE_ROOT / "experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012"))
    p.add_argument("--checkpoint", default="")
    p.add_argument("--dose-scales", default="-2,-1,-0.5,0,0.5,1,1.5,2")
    p.add_argument("--dose-n-cells", type=int, default=128)
    p.add_argument("--dose-cytokines", default="IFN-alpha1,IFN-beta,TNF-alpha,IL-6,IL-10")
    p.add_argument("--train-h5ad", default=str(CX / "outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_test2.h5ad"))
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-dose", action="store_true")
    return p.parse_args()


def pair_table(npz_path: str, dataset: str, families: dict) -> pd.DataFrame:
    t = load_delta_tensors(Path(npz_path))
    rows = []
    for i, ct in enumerate(t["cell_types"]):
        for j, k in enumerate(t["cytokines"]):
            dp, dr = t["pred_delta"][i, j], t["real_delta"][i, j]
            if not (np.isfinite(dp).all() and np.isfinite(dr).all()):
                continue
            rn = float(np.linalg.norm(dr))
            pn = float(np.linalg.norm(dp))
            rows.append({
                "dataset": dataset, "cell_type": str(ct), "cytokine": str(k),
                "family": family_of(str(k), families),
                "pred_l2": pn, "real_l2": rn,
                "ratio": pn / rn if rn > 1e-8 else np.nan,
                "cosine": cosine(dp, dr),
            })
    return pd.DataFrame(rows)


def fit_scales(df: pd.DataFrame) -> pd.DataFrame:
    """Least-squares scalar s minimising ||s * pred - real|| using l2 norms: s = real/pred."""
    rows = []
    for (ct, fam), g in df.groupby(["cell_type", "family"]):
        r = g["real_l2"].to_numpy()
        p = g["pred_l2"].to_numpy()
        ok = np.isfinite(r) & np.isfinite(p) & (p > 1e-8)
        if ok.sum() < 1:
            continue
        # s = argmin_s sum (s p - r)^2 = (p·r)/(p·p)
        s = float(np.dot(p[ok], r[ok]) / np.dot(p[ok], p[ok]))
        rows.append({"cell_type": ct, "family": fam, "scale": s, "n": int(ok.sum())})
    if rows:
        return pd.DataFrame(rows)
    # fallback: one scalar per cell type, pooling families
    for ct, g in df.groupby("cell_type"):
        r = g["real_l2"].to_numpy()
        p = g["pred_l2"].to_numpy()
        ok = np.isfinite(r) & np.isfinite(p) & (p > 1e-8)
        if ok.sum() < 1:
            continue
        s = float(np.dot(p[ok], r[ok]) / np.dot(p[ok], p[ok]))
        for fam in g["family"].unique():
            rows.append({"cell_type": ct, "family": fam, "scale": s, "n": int(ok.sum())})
    return pd.DataFrame(rows)


def apply_scales(df: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    if scales is None or scales.empty or "cell_type" not in scales.columns:
        m = df.copy()
        m["scale"] = 1.0
    else:
        m = df.merge(scales, on=["cell_type", "family"], how="left")
        m["scale"] = m["scale"].fillna(1.0)
    m["calibrated_l2"] = m["pred_l2"] * m["scale"]
    m["calibrated_ratio"] = m["calibrated_l2"] / m["real_l2"].replace(0, np.nan)
    return m


def main() -> None:
    a = parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    families = load_families()
    tables = []
    for name, path in [("parse", a.parse), ("kang", a.kang), ("gse178429", a.gse178429)]:
        if not Path(path).is_file():
            print(f"[skip] missing {name} {path}", flush=True)
            continue
        tables.append(pair_table(path, name, families))
        print(f"      {name}: {tables[-1].shape[0]} pairs", flush=True)
    if not tables:
        raise SystemExit("no delta-tensor tables loaded")
    df = pd.concat(tables, ignore_index=True)
    df.to_csv(out / "c5_pairs.csv", index=False)

    datasets = sorted(df.dataset.unique())
    lodo_rows = []
    for held in datasets:
        train = df[df.dataset != held]
        test = df[df.dataset == held]
        scales = fit_scales(train)
        cal = apply_scales(test, scales)
        lodo_rows.append({
            "held_out": held,
            "raw_ratio_mean": float(test["ratio"].mean()),
            "cal_ratio_mean": float(cal["calibrated_ratio"].mean()),
            "cal_ratio_sd": float(cal["calibrated_ratio"].std()),
            "n": int(len(test)),
        })
        scales.to_csv(out / f"c5_scales_holdout_{held}.csv", index=False)
    lodo = pd.DataFrame(lodo_rows)
    lodo.to_csv(out / "c5_lodo.csv", index=False)

    # G9: LODO calibrated ratio within 2x between-dataset SD of 1.0
    cal_means = lodo["cal_ratio_mean"].to_numpy()
    between_sd = float(np.std(cal_means, ddof=1)) if len(cal_means) > 1 else 0.0
    # equivalently: each |cal_ratio - 1| <= 2 * sd of the three dataset means around 1
    # use SD of (cal_ratio - 1)
    err = np.abs(cal_means - 1.0)
    g9 = bool(len(err) and np.all(err <= GATES["G9_sd_margin"] * max(between_sd, 1e-6)))

    plot_grouped_metric_bars(
        pd.concat([
            lodo.assign(series="raw", value=lodo["raw_ratio_mean"], category=lodo["held_out"]),
            lodo.assign(series="calibrated", value=lodo["cal_ratio_mean"], category=lodo["held_out"]),
        ]),
        category_col="category", series_col="series", value_col="value",
        out_dir=out, figure_stem="c5_lodo_ratio",
        description="C5 leave-one-dataset-out magnitude ratio (pred/real)",
        xlabel="held-out dataset", ylabel="mean ||pred|| / ||real||",
        title="C5 magnitude calibration LODO", hline=1.0, hline_label="identity",
    )

    dose_summary = {}
    if not a.skip_dose:
        print("[dose] signed scaling of ESM2 pert embedding", flush=True)
        sys.path.insert(0, str(STATE_ROOT / "src"))
        from state.tx.models.state_transition import StateTransitionPerturbationModel
        ckpt = Path(a.checkpoint) if a.checkpoint else Path(a.model_dir) / "checkpoints/best.ckpt"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = StateTransitionPerturbationModel.load_from_checkpoint(str(ckpt), map_location=device)
        model.eval().to(device)
        pmap = torch.load(Path(a.model_dir) / "pert_onehot_map.pt", map_location="cpu", weights_only=False)
        if not (isinstance(pmap, dict) and torch.is_tensor(next(iter(pmap.values())))):
            pmap = torch.load("/iridisfs/ddnb/Luke/data/parse-10M-90cytokines/esm2_pert_features.pt",
                              map_location="cpu", weights_only=False)
        import anndata as ad
        adata = ad.read_h5ad(a.train_h5ad, backed="r")
        pbs = np.where(adata.obs["cytokine"].astype(str).to_numpy() == "PBS")[0]
        rng = np.random.default_rng(a.seed)
        take = rng.choice(pbs, size=min(a.dose_n_cells, pbs.size), replace=False)
        z = torch.from_numpy(np.asarray(adata.obsm["X_cxp"][take], dtype=np.float32)).to(device)
        adata.file.close()
        scales = [float(x) for x in a.dose_scales.split(",")]
        cyts = [c.strip() for c in a.dose_cytokines.split(",") if c.strip()]
        slen = int(getattr(model, "cell_sentence_len", 128) or 128)

        def pred_at(z_b, pe):
            n = z_b.shape[0]
            outs = []
            with torch.no_grad():
                for s in range(0, n, slen):
                    zb = z_b[s:s + slen]
                    p = pe[s:s + slen]
                    if zb.shape[0] < slen:
                        pad = slen - zb.shape[0]
                        zb = torch.cat([zb, zb[-1:].expand(pad, -1)])
                        p = torch.cat([p, p[-1:].expand(pad, -1)])
                    pred = model.forward({"ctrl_cell_emb": zb, "pert_emb": p}, padded=False)
                    if pred.ndim == 3:
                        pred = pred.reshape(-1, pred.shape[-1])
                    outs.append(pred[: min(slen, n - s)])
            return torch.cat(outs, 0) - z_b

        dose_rows = []
        for cname in cyts:
            if cname not in pmap:
                continue
            base = pmap[cname].float().to(device)
            d1 = pred_at(z, base.expand(z.shape[0], -1)).mean(0).cpu().numpy()
            for sc in scales:
                d = pred_at(z, (sc * base).expand(z.shape[0], -1)).mean(0).cpu().numpy()
                dose_rows.append({
                    "cytokine": cname, "scale": sc,
                    "cosine_vs_plus1": cosine(d, d1) if sc != 0 else np.nan,
                    "l2": float(np.linalg.norm(d)),
                    "l2_signed": float(np.dot(d, d1) / (np.linalg.norm(d1) + 1e-8)),
                })
        dose = pd.DataFrame(dose_rows)
        dose.to_csv(out / "c5_dose.csv", index=False)
        if not dose.empty:
            plot_small_multiples_scatter(
                dose.assign(facet=dose.cytokine, x=dose.scale, y=dose.l2_signed),
                facet_col="facet", x_col="x", y_col="y",
                out_dir=out, figure_stem="c5_dose_linearity",
                description="C5 signed-dose probe: projection on +1 direction vs scale",
                xlabel="ESM2 scale", ylabel="projection on +1 delta", identity=False,
            )
            dose_summary = {"n_cytokines": int(dose.cytokine.nunique()),
                            "cosine_neg1_mean": float(dose.loc[dose.scale == -1, "cosine_vs_plus1"].mean())
                            if (-1 in set(dose.scale)) else None}

    summary = {
        "kind": "cxp_capability_c5",
        "lodo": lodo.to_dict(orient="records"),
        "between_dataset_sd": between_sd,
        "g9_calibration_ok": g9,
        "dose": dose_summary,
    }
    write_json(out / "c5_summary.json", summary)
    write_json(out / "report.json", {"experiment_id": "cxp_capability_c5", "seed": a.seed,
                                     "status": "success", "metrics": {
                                         "g9_calibration_ok": int(g9),
                                         "between_dataset_sd": between_sd,
                                         "cal_ratio_mean": float(np.mean(cal_means)) if len(cal_means) else None,
                                     }, "schema_version": "1.0"})
    print(lodo.round(3).to_string(index=False), flush=True)
    print(f"G9 {'PASS' if g9 else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
