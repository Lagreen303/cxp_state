# Future directions: model overhaul options and a rank-based TF representation

Written 2026-12-10. **This is a parked design document, not current work.** The project's
focus remains the existing results and sharpening the paper outputs. Nothing here should be
started before the Tier 1 null-transfer question settles what the paper claims.

---

## Part 1 — How far to go with the transition model

### 1.1 What the diagnostics already tell us about where gains are available

Four measurements constrain this decision and should be read before choosing an option.

* The observed response is ~44% cytokine main effect and ~43% cell-type x cytokine
  interaction once noise is removed, and **only 32.2% of the measured per-cell signal is
  reproducible at all** (split-half). The main effect is estimated at r 0.813, the
  interaction at r 0.202.
* CxP does not reach the cytokine main effect alone (WMSE 0.0650 vs 0.0611), i.e. it is
  losing on the part a ninety-row lookup table does perfectly.
* Its predictions sit closer to the baselines than to the truth (sign concordance 0.674 with
  the cytokine mean, 0.526 with the observed), and its departures from them are correctly
  directed but ~3x too large (optimal weight 0.32).
* Miller et al. (Nat Biotechnol, doi 10.1038/s41587-026-03307-w) argue the OPPOSITE of what
  an earlier draft of this document claimed, and the correction matters. Their title is
  "Deep learning perturbation models can outperform baselines on calibrated metrics", and
  their finding is that earlier benchmarks reporting failure used miscalibrated metrics;
  under well-calibrated ones, deep models CAN beat uninformative baselines.

  **Our result is therefore a counter-example inside their own framework**, and a harder one.
  We applied their calibration and CxP still loses — not to an uninformative baseline, but to
  INFORMATIVE training-derived predictors (cytokine mean, additive, matched lookup) that
  their comparison does not include. That distinction should be made explicitly in the paper:
  surviving calibration against a no-change control is a much weaker test than losing to a
  ninety-row lookup table.

The inference that **the available gains are in the target, the objective and the evaluation
rather than the backbone** therefore rests on OUR measurements alone, not on corroboration
from the published benchmark. Miller et al. in fact leave open that architecture can matter.
The argument for starting with the target rather than the backbone is still the stronger one
here — a 0.202-reproducibility target and a model that loses on the easy component are
specific, local diagnoses — but it is an inference from this project's data, and should be
presented as such.

### 1.2 Options, ordered by expected return per unit cost

**A. Change what is predicted, keep everything else (recommended first).**
Residual training: predict the response after subtracting the training-set cytokine main
effect, so capacity targets the interaction exclusively; add the main effect back at
inference. One line in the data loader; the VAE, the 64-d latent and the frozen decoder are
untouched, so no dataset needs re-encoding. Pre-registered risk: the residual has split-half
reproducibility 0.202, so the model may learn to predict ~zero and collapse back to the
cytokine mean. That is itself a publishable scope statement.

**B. Change the objective.** MSE on per-cell deltas is minimised by shrinking under
uncertainty, which is what the measured 0.538 magnitude ratio looks like. Train against
donor-level targets (reproducibility rises sharply) or add a magnitude-matching term. Should
be done AFTER A, or the attribution is confounded.

**C. Change the conditioning, not the backbone.** The current checkpoint is the
`function_only` variant: `i_proj` has shape (32, 0), so the identity branch is unused and
cell type is not an input. Measured cell-type conditioning advantage is +0.016. Adding an
explicit cell-type embedding, FiLM conditioning on a control-state summary, or cross-attention
to a control-cell set are all modest, well-understood changes that attack exactly the
interaction term. This is the most promising architectural change and it is small.

**D. A deliberately minimal model of our own.** The decomposition suggests a factorised
predictor: `prediction = cytokine main effect + low-rank interaction(cell type, cytokine)`.
A bilinear or tensor-factorisation model over the 18 x 90 x 666 training tensor, regularised,
is cheap to fit, interpretable, directly targets the 43% the baselines miss, and gives a fair
reference point for any deep model. **If a deep model cannot beat this, it should not be in
the paper.** I would build this regardless of what else is done, as a baseline.

**E. Swap the backbone for a current scFM.** Honest assessment of the candidates:
  * *CPA* (compositional perturbation autoencoder) is the closest fit conceptually — it
    explicitly factorises into basal state + perturbation embedding + covariate embeddings,
    which mirrors the decomposition we measured. If any published architecture is worth
    trying, it is this one.
  * *GEARS* conditions on a GO graph; our prior is already a graph (CollecTRI), so the
    analogous move is conditioning on the regulon network rather than replacing it.
  * *scGPT* / *scFoundation* / *UCE* give embeddings, not perturbation predictions; they would
    replace the VAE, not the transition model, and our representation is the part that is
    currently working.
  * *Geneformer* uses a rank-value gene encoding and in-silico perturbation by rank shift —
    directly relevant to Part 2 below. A container is already on Iridis
    (`scFMs/Geneformer/geneformer.sif`) but **no tokenized Parse dataset survives**, so any
    use requires re-tokenization.
  * *State* itself is the current reference for this task; we are already using it.
  Expected return: low relative to A-D, cost: high. Not recommended before A-D are exhausted.

### 1.3 Recommendation

Build D as a reference, do A, then C, then B. Treat E as a comparator to cite rather than a
direction to take, unless CPA specifically is wanted as a published-architecture baseline.

---

## Part 2 — A rank-based TF representation

### 2.1 The proposal

Represent a cell by the **ranks** of its 666 regulon activities rather than the activities
themselves, before any VAE encoding: cell -> ordered list of TFs, or ranks binned into B
quantile bins. The motivation is out-of-distribution robustness — ranks are invariant to any
monotone per-cell transformation, which is the same rationale behind Geneformer's rank-value
encoding at gene level.

### 2.2 The mechanism it would and would not fix

This distinction decides the whole idea and should be stated before any experiment.

Ranking within a cell removes **per-cell** monotone effects: sequencing depth, per-cell
scaling, any transformation applied uniformly across that cell's features. It does **not**
remove **per-feature** effects: a regulon that reads systematically higher in study B than in
Parse keeps its inflated position in every study-B cell's ranking. Cross-study batch effects
in this pipeline are largely per-regulon, not per-cell, because the frozen scaling
(`e2_pre_lite_u2_v1`) is fitted on Parse and applied unchanged to external data. So the OOD
benefit may be smaller than the intuition suggests, and the honest expectation is that ranking
helps with depth and composition differences but not with platform- or protocol-driven
regulon-level shifts.

### 2.3 The four ways it could fail, and how each is tested

`scripts/rank_representation_probe.py` measures all four on data already scored, with no
retraining:

1. **Dominance.** If a handful of regulons occupy the top of almost every cell's ranking,
   the informative part of the representation is a thin tail and most of the 666 positions
   are constant. Measured as the fraction of cells in which each regulon appears in the top
   ten, and the across-cell standard deviation of each regulon's scaled rank.
2. **Transfer.** The OOD claim, tested directly: for the SAME cell type measured in Parse and
   in an external study, how similar are the mean rank profiles, and is that similarity higher
   than for the activity profiles? If ranks do not transfer better than activities, the
   premise fails.
3. **Structure.** Is cell-type identity as recoverable from ranks as from activities?
   Nearest-centroid accuracy on a held-out half, same cells, both spaces.
4. **Signal.** Ranking is a nonlinear, cell-dependent transform, so a perturbation that raises
   a regulon's activity need not raise its rank if everything else rose more. Measured as the
   sign agreement and Spearman between the rank-space delta and the activity-space delta.

### 2.4 The architectural consequence that is easy to overlook

The current decoder is a **frozen linear map from the 64-d latent to 666 activity scores**,
and every metric in the paper — sign agreement, Pearson delta, WMSE — is defined on signed
activity deltas. If the input becomes ranks, the output space question has to be answered
separately: either the model still predicts activities (ranks used only as an encoder input,
which is the cheap option and preserves all existing evaluation), or it predicts rank shifts,
in which case the decoder must be rebuilt and every metric redefined. **The cheap option is
the one worth testing first** — ranks in, activities out.

### 2.5 Decision rule

Proceed only if the probe shows all of: no small set of regulons saturating the top of the
ranking; cross-study rank-profile concordance at least as high as activity-profile
concordance; cell-type structure preserved; and perturbation direction preserved at high
agreement. If transfer is not better than activities, the premise is refuted and the idea
should be dropped rather than engineered around.


---

## Part 2 results — probe completed 2026-12-10 (job `91c066f4`, 64 s, 637,240 Parse cells)

`rank_representation_probe.csv`. Three of the four checks pass; **the one the whole idea rests
on fails.**

### Q1 Dominance — PASSES, the worry is not realised

No regulon appears in the top ten of more than **13.2%** of cells (NEUROG3, the worst case).
**Zero** regulons are in the top ten of more than half of cells, and **zero** regulons never
appear in any cell's top ten. The median across-cell standard deviation of a regulon's scaled
rank is **0.280** on a 0-1 scale, so positions genuinely move. There is no saturation and no
collapse of structure from a few dominant TFs.

**But an incidental finding here deserves attention in its own right.** The regulons most often
at the top of a cell's ranking are NEUROG3, NKX6-1, PTF1A, FOXA3, MYT1, ARID4B, TBX1, FEZF2,
TFEB, HOXA13 — pancreatic, neuronal and developmental transcription factors that have no
business dominating PBMC profiles. That strongly suggests the extreme tail of the per-cell
activity distribution is driven by small or poorly-estimated regulons rather than biology.
This is a QC observation about the scoring itself, not about the rank idea, and it should be
checked against regulon size and target coverage independently of this document.

### Q2 Transfer — FAILS, and this is the decisive one

For the same cell type measured in Parse and in an external study, Spearman between the mean
profiles, paired over **63** cell type x dataset pairs:

| representation | mean | median |
|---|---|---|
| activity | 0.2517 | 0.2504 |
| rank | 0.2343 | 0.2197 |

Ranking is **worse**, by -0.0173, Wilcoxon p < 1e-4, and ranks beat activities in only **22.2%**
of pairs. The premise of the proposal — that ranks transfer across studies better than
activities — is **refuted on the data we have**.

This is the outcome predicted by the mechanism in section 2.2. Ranking removes per-cell
monotone effects; the dominant cross-study distortion in this pipeline is per-regulon, because
the frozen scaling is fitted on Parse and applied unchanged externally. Ranking cannot remove a
per-feature shift, and by discarding magnitude it loses information that was helping.

### Q3 Structure — PASSES, marginally better

Cell-type nearest-centroid accuracy on a held-out half: Parse **0.747** rank vs **0.723**
activity (18 classes, chance 0.056). Externally rank wins on 4 of 5 datasets (GSE233917 0.845
vs 0.798, GSE289019 0.654 vs 0.620, GSE205095 0.685 vs 0.670, GSE178429 0.492 vs 0.484) and
loses on Kang (0.464 vs 0.485). Cell identity survives ranking, slightly better than in
activity space.

### Q4 Signal — PASSES

Rank-space and activity-space deltas agree in sign on **86.8%** of regulons on average
(minimum 72.4% over 58 dataset x cell type combinations) and correlate at Spearman **0.959**.
Ranking retains most of the perturbation direction, though the ~13% of signs that flip is not
negligible for a paper whose headline metric is sign agreement.

### Verdict against the pre-registered decision rule

Section 2.5 required all four to pass. Dominance, structure and signal pass; **transfer fails**,
and transfer is the entire motivation. By the rule stated before the data were seen, the
idea should be **dropped rather than engineered around**.

Two qualifications, so the door is not closed for the wrong reason. First, this tests ranking
of the CURRENT regulon activities, which already carry Parse-fitted frozen scaling; a rank
representation computed before any frozen scaling, direct from the gene-to-TF step, is a
different and untested object and might behave differently. Second, if per-regulon cross-study
shifts are the real obstacle, the targeted fix is **per-dataset re-standardisation of regulon
scores**, not ranking — and that is a far cheaper experiment that attacks the actual mechanism.
That would be the thing to try if OOD robustness is the goal.
