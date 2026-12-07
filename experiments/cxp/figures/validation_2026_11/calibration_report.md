# Calibrated-metric evaluation of CxP: adaptation of Miller et al. (Nat Biotechnol 2026)

Companions: cellsimbench_audit.md (what ports, what does not) and cxp_task_mapping.md (how
their task maps onto ours). This file records results, deviations and defects.

Source: Miller, Mejia, Leblanc, Swain, Wang & de Lima Camillo, "Deep learning perturbation
models can outperform baselines on calibrated metrics", doi 10.1038/s41587-026-03307-w.
Code vendored at commit 15361aec8392fb45a75c8c9da88ca5e6510fca97 (MIT), at
/iridisfs/ddnb/Luke/scFMs/external/cellsimbench.

## 1. What this answers

Their framework asks a question no benchmark in this field asks first: can a metric tell a
good prediction from a useless one at all? It does so by putting a positive control (the
technical duplicate: half a condition's cells predicting the other half) and a negative
control (a mean baseline) on the METRIC, and reporting the fraction of the available range the
positive control recovers -- the dynamic range fraction, DRF.

This is an EXTENSION, not a replication: their tasks hold out perturbations, ours holds out
context, and their limitations section states the unseen-context task is unaddressed.

## 2. Headline results

### 2a. Signal strength, held-out donors, vs-rest DE, p_adj < 0.05
    regulon (666) : median 124 significant features per condition, mean 129.4, 387/1620 zero
    gene (2,000)  : median   6,                                     mean  20.1, 499/1620 zero
On their scale the gene panel sits near Replogle22 K562 (3.25 DEGs, their worst-calibrated
dataset) and the regulon panel above Norman19 (102, their best).

### 2b. DRF, held-out donors, ANCHORED negative control (N1 = dataset mean)
    metric                  gene   regulon   ratio
    NIR (retrieval)         0.720   0.887     1.23
    PDS (retrieval)         0.575   0.876     1.53
    WMSE                    0.610   0.620     1.02
    weighted R2 delta       0.610   0.618     1.01
    WMAE                    0.472   0.491     1.04
    Pearson delta           0.456   0.536     1.18
    MSE                     0.333   0.410     1.23
    R2 delta                0.333   0.410     1.23
    sign agreement, top 10% 0.166   0.716     4.30
    sign agreement, all     0.015   0.386    26.36
    MAE                     0.133   0.274     2.06

THE CLAIM THAT SURVIVES: the TF activity space calibrates at least as well as gene space on
every metric, but the SIZE of the advantage spans three orders of magnitude and the metrics
fall into three groups, not two:
  near-parity, 1.01-1.23x : WMSE, weighted R2 delta, WMAE, Pearson delta, MSE, R2 delta, NIR
  intermediate, 1.5-2.1x  : perturbation discrimination (1.53x), MAE (2.06x)
  large, 4.3-26x          : sign agreement top 10% (4.30x), all features (26.36x)
An earlier summary of this table said the spaces were "equally calibrated except on sign
metrics". That was wrong: MAE is an error metric and perturbation discrimination a retrieval
metric, and both diverge by more than the weighted and correlation metrics do. What is
specific to the sign metrics is not that they alone separate the spaces but the MAGNITUDE:
all-feature sign agreement is effectively INERT in gene space (DRF 0.015) -- it cannot
separate a near-perfect positive control from an uninformative baseline -- while remaining
usable in TF space (0.386).

Their own metric ranking replicates: retrieval and weighted metrics calibrate best, MSE and
Pearson delta are mediocre, R2 delta is worst.

### 2c. Benchmark, held-out donors, regulon space, WMSE (lower better) / all-feature sign
    technical duplicate      0.0323 / 0.740   <- within-context ceiling
    interpolated duplicate   0.0311 / 0.725
    matched training lookup  0.0479 / 0.674
    cytokine mean            0.0635 / 0.652
    additive                 0.0633 / 0.650
    CxP model                0.0647 / 0.615
    cell-type mean           0.1020 / 0.555
    control baseline         0.1030 / 0.000
RECALIBRATION DOES NOT RESCUE THE MODEL. CxP remains behind the cytokine mean, the additive
baseline and the matched lookup on every calibrated metric, in both spaces. Against the
dataset mean, 6 of 8 predictors are significantly better, the cell-type mean is
indistinguishable (p_bonf = 1.000) and the control baseline is significantly WORSE.

### 2d. External, regulon space, five datasets
Significant regulons per condition (vs control): Kang 418, GSE178429 284, GSE205095 233,
GSE233917 180, GSE289019 **1**. GSE289019 is signal-starved and is the dataset where every
metric and every predictor degrades -- consistent with it being the single external dataset
where CxP loses on all three of sign, Pearson and Spearman against the gene arm.

All-feature sign agreement:
    dataset        tech dup (ceiling)   best cross-context   CxP model
    Kang           0.882                0.650 (cytokine)     0.553
    GSE178429      0.864                0.607 (cytokine)     0.497
    GSE205095      0.818                0.508 (cell-type)    0.499
    GSE233917      0.756                0.526 (matched)      0.538
    GSE289019      0.694                0.487 (cell-type)    0.453

THE MOST USEFUL NEW NUMBER: the WITHIN-context ceiling is 0.69-0.88, while the best
CROSS-context predictor reaches only 0.45-0.65. For the first time this separates "the model
cannot transfer" from "the data cannot be predicted", with a proper positive control. The
earlier atlas-vs-external transfer ceiling (0.51-0.67) now has a matched upper reference.

## 3. Deviations from the published method

D1  Vendored outside cxp_state, to avoid nesting a git repo inside the fork.
D2  Task is unseen CONTEXT, which the paper leaves unaddressed; all baselines redefined along
    the context axis.
D3  In regulon space "DEG" is differential regulon activity, same test, same vs-rest reference.
D4  External datasets carry ONE cytokine, so vs-rest DE is impossible and vs-control DE is used.
    This reintroduces the control bias the vs-rest convention exists to avoid and inflates
    external DRF (0.21-0.99 vs 0.02-0.89 internally). External DRF is NEVER pooled with
    internal. NIR and PDS are omitted externally (one condition cannot be ranked).
D5  Negative control must be CONTROL-ANCHORED for a cross-context task. My first DRF pass used
    the raw training mean, which carries the training context's baseline offset; measured, its
    WMSE is 3.8x worse than anchored and its retrieval score is exactly chance (0.500). That
    inflated DRF and produced a false "every metric is better calibrated in TF space, 1.5-26x".
    Both are reported; anchored is primary.
D6  DEFECT IN THIS WORK, NOT THEIRS: run_external_calibration.py scores the CxP model's RAW
    predicted profile while every baseline is control-anchored. The external MSE/WMSE columns
    for the model are therefore NOT comparable to the baselines and must not be quoted. The
    delta-based metrics (Pearson, sign agreement) are unaffected because the control is
    subtracted from both sides. Fix before any external error metric is reported.
D7  Their r2_score_on_deltas CLIPS R2 at -1.0 -- in the code, not the paper. Replicated,
    because DRF is a ratio of metric differences and the clip compresses the denominator.
D8  Their WMSE/WMAE weights are abs(score) -> min-max -> SQUARED, with duplicates aggregated by
    max. The squaring is in the code, not the paper, and materially sharpens the weighting.
D9  DRF is undefined where the negative control is already near-perfect (denominator collapses).
    One cell hits this: regulon, N2, top-10% sign agreement, which evaluates to -2076.8 and is
    reported as n.d. rather than plotted.

## 4. What this means for the manuscript

1. The sign-agreement framing needs restating. The TF space calibrates better on every metric,
   but the sign metrics are where the gap is LARGEST (4.3x and 26x) and, critically, where the
   gene-space metric is inert (DRF 0.015). So "TF space beats gene space on sign agreement,
   6 of 6 datasets" is partly a comparison between a working metric and a non-working one.
   State the DRF alongside it. Note that MAE (2.06x) and perturbation discrimination (1.53x)
   also separate the spaces appreciably, so the advantage is not confined to sign metrics.
2. The model-versus-baseline result is robust. It was not a metric artefact; it survives every
   well-calibrated metric in both spaces.
3. The positive control is the most valuable import. It converts "CxP achieves 0.615" into
   "CxP achieves 83% of the within-context ceiling, and the simple baselines reach 88%".
4. Reporting WMSE and a retrieval metric (PDS or NIR) alongside sign agreement is now
   defensible on their evidence and ours: those are the best-calibrated metrics in this setting.
