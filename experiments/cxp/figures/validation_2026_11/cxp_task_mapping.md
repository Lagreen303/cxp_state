# Task mapping: the Shift Bioscience calibration framework on the unseen-context task

Companion to cellsimbench_audit.md. Fix this before any compute; every downstream number
depends on it.

## Why a mapping is needed at all

Their two tasks hold out PERTURBATIONS. Ours holds out CONTEXT. Their limitations section
states it directly: "we focused on the unseen genetic perturbation and unseen combination
prediction tasks, leaving the unseen context task (predicting responses in unobserved cell
types, donors or conditions) unaddressed." CxP sits exactly there -- all 90 cytokines are seen
in training; what is held out is the donor (internal) or the entire dataset (external). So this
is an extension of their framework, not a replication, and every baseline has to be redefined
along the context axis rather than the perturbation axis.

## Unit of evaluation

A CONDITION is a (cell type, cytokine) pair within a held-out context. Metrics are computed on
the mean response per cell type, as a delta versus that context's own control cells. (Their
term for the corresponding object is perturbation-level pseudobulk; the quantity is the same.)

Internal task : held-out donors (test2 = Donor7, Donor8, Donor9), 18 cell types x 90 cytokines.
External task : held-out dataset (Kang, GSE178429, GSE205095, GSE289019, GSE233917),
                13/13/13/13/11 cell types x 1 cytokine, n_ctrl >= 50.

## Controls

### Positive control -- unchanged in spirit, and more informative here
TECHNICAL DUPLICATE. Random half-split of the cells of each condition IN THE HELD-OUT CONTEXT.
One half is ground truth, the other is the prediction. It carries the correct cell type, the
correct cytokine AND the correct context, so it differs from ground truth only by sampling
noise. It is the within-context ceiling.

This is worth more here than in the original setting. We already know the cross-context
transfer ceiling is low -- atlas-vs-external sign agreement 0.51-0.67 over the 666 regulons.
The technical duplicate gives the within-context ceiling for the same conditions, so the gap
between the two separates "the model cannot transfer" from "the data cannot be predicted".

INTERPOLATED DUPLICATE. Per-feature blend, alpha = 1 - p_adj, p-values from DE run ONLY on the
technical-duplicate half so evaluation weights (taken from the ground-truth half) cannot leak.

### Negative control -- this is where the mapping genuinely forks
Their mu_all averages over all TRAIN perturbations and is used to predict a HELD-OUT
perturbation, so it carries no information about the thing being predicted. Transposing that to
held-out context admits two different predictors, and they are not interchangeable:

  N1  DATASET MEAN   average of per-(cell type, cytokine) averages over ALL training conditions.
                     Equal weight per condition, per their eq. 2. Carries no information about
                     cytokine, cell type OR context. This is the literal analogue of mu_all.
  N2  CYTOKINE MEAN  the training-average response to THAT cytokine, averaged over training
                     cell types. Carries no information about the held-out context, but does
                     know which cytokine was applied.

N2 is the much harder negative control, and it is the one this project's existing baseline
table already uses -- it is what the CxP model currently loses to. N1 is the faithful port.

DECISION: compute DRF with N1 as the primary negative control, matching the paper, and report
N2 as a sensitivity analysis. They do the same kind of control-swap themselves (Supplementary
Note 2) and report that the identification of well-calibrated metrics was robust to it. If our
metric rankings differ between N1 and N2, that is itself a finding and must be reported, not
smoothed over.

CONTROL BASELINE mu_c. Mean profile of the held-out context's own control cells (PBS internally,
each external dataset's own control). Using held-out-context control cells is legitimate: the
model also receives control cells at inference.

## Retained comparators (ours, not theirs)

matched training lookup, additive, cell-type mean, no change, the CxP transition model, and
both X_state gene models. These are scored alongside, so the calibrated-metric re-benchmark is
directly comparable to the uncalibrated table we already have.

## Feature spaces

  regulon : 666 CollecTRI regulon activity scores
  gene    : the gene arm's own 2,000-HVG panel (parse_atlas_state_hvg2000.h5ad)

Caution when comparing across spaces: wmse normalises weights to sum to 1, so it is a weighted
MEAN. Unweighted MSE is also a mean over features. Both are therefore comparable across 666 and
2,000 features in a way that a weighted SUM would not be -- but the feature distributions still
differ, so cross-space comparison is of DRF (a ratio, dimensionless) rather than of raw metric
values.

## Differential-feature convention

Internal: vs rest -- DE for a condition uses all other cytokines' cells of the SAME cell type in
the same held-out context as reference, following their choice to avoid genes that shift
systematically under every perturbation.

External: vs control -- unavoidable, because each external dataset contains exactly one
cytokine, so there is no "rest" to compare against. This is a real deviation and it is expected
to inflate the apparent number of significant features (control bias is exactly what the
vs-rest convention was introduced to avoid). External DRF is therefore reported separately and
never pooled with internal DRF.

## Metrics that cannot be computed externally

NIR and PDS rank a prediction against all other conditions' ground truths. With one cytokine
per external dataset the ranking is over cell types only, which is a different quantity from
the published metric. They are reported internally and omitted externally.

## What this buys us

The headline question is not whether CxP wins. It is whether the metrics this project's claims
rest on -- pearson_delta and all-feature sign agreement -- have any dynamic range in this
setting at all. Sign agreement is not among their 18 metrics, so its calibration has never been
measured; we can measure it. If its DRF is near zero, then neither our positive result (TF
space beats gene space on sign) nor our negative one (CxP loses to simple baselines) means what
it appears to mean.
