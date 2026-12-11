#!/usr/bin/env python3
"""Compute the biological-recapitulation table behind Figure 3 (CxP regulon space).

Standalone recapitulation: CxP predictions are tested against pre-specified
interferon biology with a size-matched random-set null. No cross-arm comparison is
made, because the canonical readout is not present in the gene arm's panel
(0/5 of STAT1, STAT2, IRF9, IRF1, IRF7 survive into the 2,000 HVGs) -- that
coverage asymmetry is reported separately, as a property of the representation.

Rubric, fixed in advance:
  type I  (IFN-beta)   core = ISGF3 = STAT1, STAT2, IRF9   context = IRF1, IRF7
  type II (IFN-gamma)  core = GAF + IRF1 = STAT1, IRF1     context = STAT2, IRF9, IRF7

For each dataset x cytokine x cell type it records, for OBSERVED and PREDICTED
pseudobulk deltas: the signed delta of every named TF, the core-set mean, the
median descending rank of the core set among all 666 regulons, and the empirical
percentile of the core-set mean against N size-matched random regulon sets.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

CORE = {"type1": ["STAT1", "STAT2", "IRF9"],   # ISGF3 heterotrimer, type-I IFN receptor
        "type2": ["STAT1", "IRF1"],            # GAF (STAT1 homodimer) on GAS + IRF1
        "tnf":   ["RELA", "NFKB1"],            # canonical p65:p50 NF-kB, TNFR1
        "il11":  ["STAT3"]}                    # gp130 -> JAK -> STAT3
CONTEXT = {"type1": ["IRF1", "IRF7"],
           "type2": ["STAT2", "IRF9", "IRF7"],
           "tnf":   ["REL", "RELB", "NFKB2"],  # c-Rel; non-canonical arm
           "il11":  ["STAT1", "NFKB1"]}        # STAT1 secondary; NFKB1 per source paper
MYELOID = {"CD14 Mono", "CD16 Mono", "cDC", "pDC"}


def load(npz, cytokine):
    z = np.load(npz, allow_pickle=True)
    feats = np.array([str(x) for x in z["pathways"]])
    cts = [str(x) for x in z["cell_types"]]
    cys = [str(x) for x in z["cytokines"]]
    j = cys.index(cytokine)
    return (z["real_delta"][:, j, :].astype(np.float64),
            z["pred_delta"][:, j, :].astype(np.float64),
            feats, cts, z["n_ctrl"], z["n_cells"][:, j])


def score(vec, feats, core, rng, n_null):
    idx = np.array([np.where(feats == g)[0][0] for g in core if (feats == g).any()])
    if not len(idx):
        return None
    order = np.argsort(-vec)                      # descending
    rank = np.empty(len(vec), dtype=int)
    rank[order] = np.arange(1, len(vec) + 1)
    obs_mean = float(vec[idx].mean())
    null = vec[rng.integers(0, len(vec), size=(n_null, len(idx)))].mean(axis=1)
    return dict(core_mean=obs_mean,
                core_rank_median=float(np.median(rank[idx])),
                core_rank_best=int(rank[idx].min()),
                null_pct=float((null < obs_mean).mean()),
                null_mean=float(null.mean()), null_sd=float(null.std()),
                z=float((obs_mean - null.mean()) / (null.std() + 1e-12)),
                per_tf={g: float(vec[np.where(feats == g)[0][0]]) if (feats == g).any() else np.nan
                        for g in core})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--n-null", type=int, default=10000)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    CXP = ("/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/CollecTRI/"
           "run_cxp_v2_collectri_allcyto_donor_norelu_full_v012/eval_best.ckpt/"
           "pathway_delta_metrics/sign_concordance/delta_tensors.npz")
    EXT = {"kang": "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/kang/sign/delta_tensors.npz",
           "gse178429": "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_relabel_v2/gse178429/sign/delta_tensors.npz",
           "gse205095": "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse205095/sign/delta_tensors.npz",
           "gse289019": "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse289019/sign/delta_tensors.npz",
           "gse233917": "/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/cxp/eval_2026_12/eval_external/cxp/ext_new/gse233917/sign/delta_tensors.npz"}
    RUNS = [("Parse (held-out donor)", "IFN-beta", "type1", CXP),
            ("Kang GSE96583", "IFN-beta", "type1", EXT["kang"]),
            ("Parse (held-out donor)", "IFN-gamma", "type2", CXP),
            ("GSE178429", "IFN-gamma", "type2", EXT["gse178429"]),
            ("Parse (held-out donor)", "TNF-alpha", "tnf", CXP),
            ("GSE205095", "TNF-alpha", "tnf", EXT["gse205095"]),
            ("GSE289019", "TNF-alpha", "tnf", EXT["gse289019"]),
            ("Parse (held-out donor)", "IL-11", "il11", CXP),
            ("GSE233917", "IL-11", "il11", EXT["gse233917"])]

    allfeat = None
    rows, tfrows = [], []
    for ds, cyt, rub, npz in RUNS:
        real, pred, feats, cts, n_ctrl, n_cells = load(npz, cyt)
        if allfeat is None:
            allfeat = set(feats)
            missing = [g for g in sorted({x for v in CORE.values() for x in v}
                                         | {x for v in CONTEXT.values() for x in v})
                       if g not in allfeat]
            print("TFs absent from the 666 regulons:", missing or "none")
        core, ctx = CORE[rub], CONTEXT[rub]
        for i, ct in enumerate(cts):
            if min(int(n_ctrl[i]), int(n_cells[i])) < a.min_cells:
                continue
            for which, mat in (("observed", real), ("predicted", pred)):
                s = score(mat[i], feats, core, rng, a.n_null)
                if s is None:
                    continue
                rows.append(dict(dataset=ds, cytokine=cyt, rubric=rub, cell_type=ct,
                                 which=which, n_ctrl=int(n_ctrl[i]), n_stim=int(n_cells[i]),
                                 compartment="myeloid" if ct in MYELOID else "lymphoid",
                                 **{k: v for k, v in s.items() if k != "per_tf"}))
                for g in core + ctx:
                    hit = np.where(feats == g)[0]
                    tfrows.append(dict(dataset=ds, cytokine=cyt, cell_type=ct, which=which, tf=g,
                                       role="core" if g in core else "context",
                                       delta=float(mat[i][hit[0]]) if len(hit) else np.nan))
    df = pd.DataFrame(rows); tf = pd.DataFrame(tfrows)
    df.to_csv(out / "figure3_recapitulation.csv", index=False)
    tf.to_csv(out / "figure3_tf_deltas.csv", index=False)

    summ = {}
    for (ds, cyt), g in df.groupby(["dataset", "cytokine"]):
        for which in ("observed", "predicted"):
            s = g[g.which == which]
            if not len(s):
                continue
            summ[f"{ds} | {cyt} | {which}"] = dict(
                n_cell_types=int(len(s)),
                core_rank_median=float(s.core_rank_median.median()),
                frac_core_up=float((s.core_mean > 0).mean()),
                null_pct_median=float(s.null_pct.median()),
                frac_null_p_lt_05=float((s.null_pct > 0.95).mean()),
                myeloid_minus_lymphoid=float(
                    s[s.compartment == "myeloid"].core_mean.mean()
                    - s[s.compartment == "lymphoid"].core_mean.mean()))
    (out / "figure3_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    print(json.dumps(summ, indent=2))
    print("\nrows:", df.shape, "| tf rows:", tf.shape, "->", out)


if __name__ == "__main__":
    main()
