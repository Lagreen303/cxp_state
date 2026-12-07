# Audit: Shift Bioscience calibration framework, for adaptation to CxP

Source: https://github.com/shiftbioscience/Perturbation-Models-Outperform-Baselines
Paper: Miller, Mejia, Leblanc, Swain, Wang & de Lima Camillo, "Deep learning perturbation
models can outperform baselines on calibrated metrics", Nature Biotechnology,
doi 10.1038/s41587-026-03307-w. Article licence: CC BY 4.0.
Repo licence: **MIT**, Copyright (c) 2025 Shift Bioscience -- permissive, adaptation allowed
with attribution.
Vendored at pinned commit **15361aec8392fb45a75c8c9da88ca5e6510fca97** (2026-04-22,
'Merge pull request #3 from shiftbioscience/revision'), cloned to
/iridisfs/ddnb/Luke/scFMs/external/cellsimbench.

## Verdict

The metric layer ports to regulon space with NO change. The differential-expression layer,
the data manager and the task definition all need adapting.

## What is feature-space agnostic (reusable verbatim)

Every metric primitive in `cellsimbench/core/data_manager.py` takes bare numpy arrays and
contains no gene identity whatsoever:

    mse(x1, x2)                       = mean((x1-x2)**2)
    mae(x1, x2)                       = mean(|x1-x2|)
    wmse(x1, x2, w)                   = sum( (w/sum(w)) * (x1-x2)**2 )      # weights normalised to 1
    wmae(x1, x2, w)                   = sum( (w/sum(w)) * |x1-x2| )
    pearson(x1, x2)                   = corrcoef(x1, x2)[0,1]
    r2_score_on_deltas(dt, dp, w)     = sklearn r2_score, optional sample_weight

`cellsimbench/core/metrics_engine.py` wraps these. Checked for gene-specific tokens
(var_names / gene_names / adata / symbol / hallmark) in the bodies of _calculate_mse,
_calculate_wmse, _calculate_wmae, _calculate_pearson_delta_direct, _calculate_r2_delta_direct,
_calculate_weighted_r2_delta_direct and _calculate_nir_scores: NONE found in any of them.
NIR is a pure distance-ranking over a (conditions x features) matrix; PDS is the same with L1.

## What is gene-specific (must be re-implemented per space)

1. DEG computation. Scores and adjusted p-values come from scanpy rank_genes_groups keyed on
   gene names, stored in `adata.uns['pvals_adj_df_dict_gt']` and score/name dicts.
2. The hallmark gene-set library and the GSEA worker (`run_gsea`, `_load_hallmark_library`) --
   not needed for our deliverables.
3. The KNN-Jaccard graph metric -- optional, not in our metric list.
4. `DataManager` assumes an AnnData whose var_names are genes and whose obs carries a
   covariate + perturbation pair.

## Exact definitions extracted (these are what we must reproduce)

### Weights for WMSE / WMAE / weighted R2-delta
From `DataManager._precompute_deg_weights`, per (covariate, perturbation):
    scores -> abs() -> min-max normalise to [0,1] -> SQUARE -> duplicates aggregated by max
    -> reindexed to var_names, missing filled 0.
Note the squaring: it is not in the paper text and materially sharpens the weighting.
DE is computed "vs rest" (all other perturbed cells), not vs control -- deliberate, so that
genes changing systematically across all perturbations do not dominate.

### Interpolated duplicate (positive control)
From `data/add_interpolated_baseline.py`:
    alphas = 1 - pvals ; alphas = nan_to_num(alphas, nan=0.0)
    pred   = alphas * technical_duplicate + (1 - alphas) * mean_baseline
p-values come from DE run ONLY on the held-out technical-duplicate half, so the weights used
for evaluation (from the ground-truth half) cannot leak into the positive control.

### Mean baseline (negative control), paper eq. 2
    mu_all = (1/M) * sum_i ( mean of cells in perturbation i )
Average of averages -- every perturbation weighted equally, NOT every cell equally.

### Technical duplicate (positive control input)
Random half-split of each perturbation's cells; one half is ground truth, the other the
prediction. Technical-duplicate cells are excluded from the DE used to build alpha.

### DRF, paper eq. 7
    DRF = ( m(y_hat_p) - m(y_hat_n) ) / ( m(y) - m(y_hat_n) + eps )
with y = ground-truth half, y_hat_p = interpolated duplicate, y_hat_n = mean baseline.
Defined per perturbation. Undefined-by-construction cases (e.g. Pearson delta-ctrl for the
control baseline, where the prediction vector is identically zero) are handled by swapping the
negative control; for model benchmarking such predictors are omitted rather than substituted.

## Deviations we are committing to, with reasons

D1. Vendored to /iridisfs/ddnb/Luke/scFMs/external/cellsimbench, NOT inside cxp_state, to avoid
    nesting a git repository inside the fork. (Plan said cxp_state/external.)
D2. Task is UNSEEN CONTEXT (held-out donor, held-out dataset), which the paper's own limitations
    section states is unaddressed. All baselines are therefore redefined along the context axis
    rather than the perturbation axis; see the task-mapping note.
D3. In the 666-regulon space, "DEG" becomes differential regulon activity over the same cells
    with the same test and the same vs-rest reference.
D4. External datasets carry a single cytokine each, so vs-rest DE is impossible there and
    control-referenced DE must be used; NIR and PDS are undefined with one condition to rank.
