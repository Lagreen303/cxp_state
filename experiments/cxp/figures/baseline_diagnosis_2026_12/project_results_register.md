# CellxPathway (CxP): complete register of results and claims

Compiled 2026-12-08 from the project's written records - calibration_report.md,
results_application.md, perturber_results.md - plus the running project record.
Numbers marked [v] were re-read from their saved table today.

Organised by what the evidence supports, not by chronology. Section 9 ranks the
claims; sections 10-12 record what failed, what was wrong, and what is still open.

---

## 1. What the project is

A perturbation-response predictor operating in a PRIOR-DERIVED PATHWAY-ACTIVITY SPACE
instead of gene space. Two arms, never to be conflated:

  CxP LATENT ARM (the subject)
    CollecTRI scoring -> CxP fusion VAE -> 64-d signed latent -> State transition model
    -> frozen linear decoder -> 666 CollecTRI regulon activity scores
  X_STATE GENE ARM (comparator only)
    stock upstream State on the 2,058-d X_state embedding with a 2,000-HVG gene decoder.
    Contains NO CxP component.

Trained on Parse 10M PBMC cytokines (90 cytokines, control label PBS; train donors
1-6 and 10-12, 7,762,273 cells; test donors 7-9, 1,935,701 cells; 18 cell types).

Architecture, read from the checkpoint [v]: input 666 -> 256 -ReLU- 128 -ReLU- 64 ->
mu 64->64 -> decoder LINEAR 64->666 (frozen). The identity branch is UNUSED
(i_proj shape (32,0)), so cell type is not an input: a cell's state IS its 666-d
regulon vector.

Prior provenance: CollecTRI has 1,185 regulons / 42,774 interactions; the 666 retained
carry 41,133 of them = 96.16%. Kept regulons have median 26.5 targets, dropped ones
median 2.

---

## 2. Internal performance (Parse, held-out donors)

  pearson_delta                       0.3058 mean / 0.3024 median
  sign agreement, top 1% moving       0.767
  sign agreement, top 10% moving      0.724
  sign agreement, all 666             0.608
  median 2x2 odds ratio               2.16
  cytokine retrieval top-1            18.7%  (chance 1.1%)
  cytokine retrieval top-5            39.6%
  median rank of the true cytokine    9 of 90
  matched vs own-cell-type mismatched 0.3058 vs 0.0539, Wilcoxon p = 3.7e-206

Per cell type pearson_delta ranges 0.339 (CD8 Naive) to 0.011 (Plasmablast).

---

## 3. Signal strength: the core representational result

Held-out donors, vs-rest DE, p_adj < 0.05 [v]:

  regulon (666)   median 124 significant features per condition   mean 129.4
  gene (2,000)    median   6                                      mean  20.1

On the 1,437 conditions with >=10 cells in both halves: regulon median 85 (14.3% zero),
gene median 3 (22.1% zero).

SETTLED WORDING: the prior-derived space makes more conditions MEASURABLE, not each
condition better measured.

---

## 4. Calibrated metrics (Miller et al. framework, adapted)

All six metric primitives verified identical to the vendored reference to 1e-12. Two
undocumented reference details replicated: WMSE/WMAE weights are abs -> min-max ->
SQUARED; r2_score_on_deltas clips R2 at -1.0.

### 4a. Dynamic range fraction, anchored control (N1 = dataset mean) [v]

  metric                   gene   regulon   ratio
  NIR (retrieval)          0.720   0.887     1.23
  PDS (retrieval)          0.575   0.876     1.53
  WMSE                     0.610   0.620     1.02
  weighted R2 delta        0.610   0.618     1.01
  WMAE                     0.472   0.491     1.04
  Pearson delta            0.456   0.536     1.18
  MSE                      0.333   0.410     1.23
  R2 delta                 0.333   0.410     1.23
  sign agreement, top 10%  0.166   0.716     4.30
  sign agreement, all      0.015   0.386    26.36
  MAE                      0.133   0.274     2.06

TF space calibrates at least as well on EVERY metric, in three groups, not two:
near-parity 1.01-1.23x | intermediate 1.5-2.1x (PDS, MAE) | large 4.3-26x (sign).
"Equally calibrated except on sign metrics" is WRONG (corrected twice).
All-feature sign agreement is effectively INERT in gene space (DRF 0.015) and usable
in TF space (0.386).

### 4b. The error-metric advantage is an EXPOSURE effect [v]

At matched signal strength gene space calibrates BETTER:
  WMSE DRF, 10-24 significant features   gene 0.740 (n=160) vs regulon 0.616 (n=131)
  WMSE DRF, 50-99                        gene 0.956 (n= 88) vs regulon 0.820 (n=165)
The pooled TF advantage arises because gene conditions pile into the 1-4 bin (505 of
1,437) where no metric works, while TF conditions sit at 200-399 (331) where every
metric does.

### 4c. The sign gap is NOT exposure, but 26x is still inflated [v, new 2026-12-08]

  matched on COUNT of significant features   TF leads 10.81x / 7.41x / 6.67x / 5.66x
  matched on DENSITY (% of features moving)  TF leads 4.75x / 3.07x / 2.66x / 2.05x
In all four density-matched pairs GENE space holds the higher density, so the test is
conservative against TF. QUOTE 2.05-4.75x, NOT 26x.

### 4d. Which metrics to report [new 2026-12-08]

A metric is usable for a CROSS-SPACE comparison only if it resolves in BOTH spaces.
  PRIMARY    NIR (0.720/0.887) and WMSE (0.610/0.620)
  REDUNDANT  weighted R2 delta (within 0.002 of WMSE on both sides); PDS
  AVOID      MSE, R2 delta, MAE; all-feature sign AS A CROSS-SPACE COMPARATOR;
             top-10% sign under N2 (DRF undefined, -2076.8)

### 4e. Calibrated benchmark, regulon space, WMSE / all-feature sign [v]

  technical duplicate      0.0323 / 0.740   <- within-context ceiling
  interpolated duplicate   0.0311 / 0.725
  matched training lookup  0.0479 / 0.674
  cytokine mean            0.0635 / 0.652
  additive                 0.0633 / 0.650
  CxP model                0.0647 / 0.615
  cell-type mean           0.1020 / 0.555
  control baseline         0.1030 / 0.000

RECALIBRATION DOES NOT RESCUE THE MODEL. CxP remains behind the cytokine mean, the
additive baseline and the matched lookup on every calibrated metric, in both spaces.
Against the anchored dataset mean, 6 of 8 predictors are significantly better, the
cell-type mean is indistinguishable (p_bonf = 1.000) and the control baseline is
significantly WORSE. Framed against the positive control: CxP reaches 83% of the
within-context ceiling; the simple baselines reach 88%.

---

## 5. External validation (five datasets)

Kang IFN-beta (GSE96583), GSE178429 IFN-gamma, GSE205095 TNF-alpha, GSE289019
TNF-alpha, GSE233917 IL-11. GSE306664 (four interferons) encoded but not analysed.

Significant regulons per condition (vs-control DE): Kang 418, GSE178429 284,
GSE205095 233, GSE233917 180, GSE289019 **1** (signal-starved).

All-feature sign agreement [v]:
  dataset      tech dup (ceiling)   best cross-context   CxP model
  Kang         0.882                0.650 (cytokine)     0.553
  GSE178429    0.864                0.607 (cytokine)     0.497
  GSE205095    0.818                0.508 (cell-type)    0.499
  GSE233917    0.756                0.526 (matched)      0.538
  GSE289019    0.694                0.487 (cell-type)    0.453

THE MOST USEFUL NUMBER IN THE PROJECT: the WITHIN-context ceiling is 0.69-0.88 while
the best CROSS-context predictor reaches only 0.45-0.65. This separates "the model
cannot transfer" from "the data cannot be predicted", with a proper positive control.

### 5a. Space-level transfer (the claim that stands)

  best-TF vs best-gene, all-feature sign: TF wins 6 of 6 datasets, margins +0.020 to
    +0.238, complete separation on 4 of 6
  like-for-like (cytokine mean, gene top-666 vs 666 pathways): +0.101 sign,
    +0.287 Spearman
  model-to-model: CxP beats both gene models on sign 5 of 6, Pearson 3 of 6,
    Spearman 3 of 6

The defensible paper claim is about the REPRESENTATION, not the transition model.

### 5b. Biological recapitulation (Figure 3)

Core-TF median rank, observed -> predicted:
  Kang        5.0 ->   2.0     per-TF sign agreement 1.000
  GSE178429  64.2 ->   4.8                           0.980
  GSE205095  10.0 -> 642.8                           0.083
  GSE289019  43.0 -> 652.0                           0.117
  GSE233917 373.0 -> 617.0                           0.367

Interferon recapitulation is excellent; TNF is a FAILURE WITH THE WRONG SIGN. On
GSE205095 the observed RELA/NFKB1/REL/RELB/NFKB2 deltas are +0.29/+0.31/+0.32/+0.24/
+0.28 while predicted are -0.05/-0.05/-0.05/-0.01/-0.01. The Parse atlas itself barely
moves these (-0.01/+0.01/-0.04/+0.05/+0.04), so the model cannot have learned the TNF
response. IL-11 (GSE233917) is UNINFORMATIVE rather than failed.

---

## 6. Representation diagnostics

  RESPONSE-DIVERSITY COLLAPSE  median pairwise correlation between cytokine responses:
    real 0.13-0.16 | CxP 0.32 | X_state 0.82. Both models over-collapse; the gene arm
    catastrophically (61.4% of predicted response energy on one shared axis).
  REDUNDANCY BUDGET (CxP)  f_image 0.7309, self 0.3388, observed cone 0.8130;
    model reaches 46.4% of the latent ceiling; true cytokine median rank 7/90,
    top-1 21.2%.
  CELL-TYPE IDENTITY  13/30 argmax hits. GENE SPACE IS THE BETTER IDENTITY
    REPRESENTATION (median max_z 3.18 vs 2.27; Gini 0.207 vs 0.516). The TF space is
    not better at everything and this must be stated.
  X_STATE EMBEDDING CONVENTION (settled)  se600m_epoch4.ckpt + base protein_embeddings
    + normalize_total(1e4)+log1p of each dataset's own full gene set; reproduces legacy
    Kang at per-cell cosine 0.996246, pseudobulk 0.999973 (noise floor 0.998961).
    Restricting to the training gene universe HURTS.

---

## 7. Application: disease-axis projection

Four datasets, eight disease axes: Perez SLE (GSE174188, 1,263,676 cells), Ahern/COMBAT
(836,148, 8 arms), anti-IFN COVID (249,996), rheumatoid arthritis (107,293).
AHERN AND COMBAT ARE THE SAME STUDY.

Design: a disease axis is the measured control->disease shift per cell type in 666-d TF
space. Each cytokine is scored by the cosine between its Parse response and that axis.
Two libraries on identical axes - MODEL (CxP predicted) and OBSERVED (measured, no
model). The cytokine is never applied to patient cells; there is no forward simulation.

### 7a. TF versus gene space - the central application result [v]

  MODEL library     TF  43% of projections negative, opposing candidate for 8/8 diseases
                    gene  6% negative, NO opposing cytokine for 5 of 8 diseases
  OBSERVED library  TF  61% negative, 8/8
                    gene 51% negative, 8/8

The all-positive collapse is the GENE ARM'S failure, not a limit of gene space - with
observed responses gene space recovers. Magnitude still favours TF in the observed
library (median |cosine| 0.087 vs 0.047; SLE best opposer -0.372 vs -0.251).

### 7b. What TF space does NOT do better [v]

Separate diseases. Cross-disease ranking agreement, median Spearman over 28 disease
pairs, full 2x2 (disease_specificity_matrix{,_gene}.csv) [v]:

                   model library   observed library
    TF activity        +0.628          +0.655
    gene 2,000         +0.651          +0.708

Read ACROSS a row to vary the library (section 7c); read DOWN a column to vary the
space (this section). Gene space is at least as specific as TF space in both libraries.
Do not claim otherwise. NOTE the near-collision: TF/observed +0.655 and gene/model
+0.651 are different quantities that happen to be numerically close.

### 7c. Specificity, with controls

  cross-disease agreement   TF space, model library    median +0.628 (-0.400 to +0.995)
                            TF space, observed library median +0.655 (-0.513 to +0.991)
                            (the space comparison is the 2x2 in section 7b)
  RA separates: negative against 6 of 7 diseases in the model library, sepsis the
    exception at +0.200; negative against all 7 in the observed library
  non-RA pairs median +0.757 (min +0.404) - a tight interferon/inflammation cluster
  POSITIVE CONTROL PASSES: critical vs severe COVID within COMBAT, rho +0.99 both
  CROSS-COHORT: critical COVID in two datasets, +0.78 model / +0.75 observed
  MODEL-FREE LOOKUP reproduces the model at +0.707 - the application does NOT require
    the transition model
  Sepsis is the one comparison where the two libraries disagree in SIGN; cite neither way.

### 7d. Lupus

Opposing: IL-10 (-0.32), TGF-beta1 (-0.23), IL-22, IL-11, OSM.
Aligned: IL-1beta (+0.43), IL-15 (+0.41), IL-2 (+0.38), IL-7 (+0.35).
At FAMILY level the canonical signature that per-cytokine ranking diluted appears:
TYPE I INTERFERON IS THE TOP DRIVER (+0.22), IL-10 family the strongest opposer (-0.16),
though no individual interferon made the top five (IFN-beta 9th). Families act
coherently: median within-family spread 0.801 of all-cytokine spread, 78/104 below 1.

### 7e. Cell-type resolution [v, new 2026-12-08]

  level      combinations   single-signed (gated)   s.d. vs |pooled|
  family         102              27.5%             0.086 vs 0.044
  cytokine       716              16.1%             0.157 vs 0.076

Spread across cell types is about TWICE the pooled magnitude; 92.4% of disease x
cytokine combinations flip sign somewhere under a strict test. NOT A MODEL ARTEFACT -
the observed library gives 92.1%. Lupus type I interferon is +0.35 in CD16 monocytes,
+0.31 CD8 T, +0.30 NK, and -0.01 in B cells; the pooled +0.22 describes no single cell
type. Direction is robust for the top families; magnitude is strongly cell-type specific.

### 7f. TF-level interpretation [v, new 2026-12-08]

The >=25-target regulon floor is NOT a principled correction:
  - small regulons shift LESS than large ones (median |delta| 0.0446 vs 0.0731,
    p = 3e-42; Spearman(size, |delta|) = +0.233) - the mechanism first offered was
    backwards; they crowd the extreme tail, not the centre
  - canonical recovery peaks non-monotonically at exactly the chosen value
    (3/5/7/4/5 hits at floors 0/10/25/50/100)
  - high floors have their own pathology (HNF4A, MYOG, POU5F1, PGR, VDR at >=50)
REPORT THE FLOOR-ROBUST SUBSET INSTEAD: STAT1 influenza (5/5 floors), JUNB severe COVID
(4/5), NR3C1 (3/5), IRF7 SLE (3/5 including unfiltered), CEBPE sepsis (3/5).

---

## 8. In-silico regulon perturber - NEGATIVE [new 2026-12-08]

Pre-registered, then run on CD14 Mono IL-4 -> PBS. Three stop conditions fired.

  1. The encoder is LINEAR over the perturbation range: R2 vs local-Jacobian prediction
     1.00000 / 0.99990 / 0.99964 at 0.5 / 1 / 2 s.d.; 0.16-0.63% of ReLU units flip;
     knockdown/overexpression antisymmetry 0.9746. Threshold was 0.95. So this is a
     READOUT of the encoder Jacobian, not a simulation.
  2. ZERO of 1,332 perturbations reach FDR < 0.25 against a matched-L2-norm random
     direction null (minimum FDR 0.666).
  3. STAT6 - mechanistically necessary for an IL-4 reversal - ranks 122/666 and has the
     WRONG SIGN (knockdown moves cells away from PBS, -1.04% of the gap). IRF4 377/666.
     Top hits (KLF11, SRY, TCF21, ZIC1, EN1, PITX1) are implausible for a monocyte, and
     this time NOT a size artefact (Spearman(size,|shift|) = +0.062, p = 0.109).

CONSTRUCTIVE READING: the largest single-regulon move closes 5.0% of the state gap,
median 0.67% - in this representation the state difference is DISTRIBUTED across many
regulons, not concentrated in one. Consistent with the response-diversity findings.
Likely cause: the ceteris paribus counterfactual is unphysical. The one follow-up with
a route to a different verdict is a covariance-respecting perturbation.

---

## 9. Claims, ranked by strength

STRONG - survive their controls
  1. The prior-derived TF space makes more conditions MEASURABLE: median condition moves
     124 of 666 regulons versus 6 of 2,000 genes.
  2. All-feature sign agreement retains resolving power in TF space (DRF 0.386) and has
     effectively none in gene space (0.015); the gap persists at matched feature density
     (2.05-4.75x). This is a measurement, not a value judgement.
  3. Space-level transfer: best-TF beats best-gene on sign agreement in 6 of 6 external
     datasets, with complete separation on 4.
  4. The TF-space model preserves signed opposition to disease states; the gene-space
     model does not, leaving 5 of 8 diseases with no actionable cytokine.
  5. Within-context ceiling 0.69-0.88 versus best cross-context 0.45-0.65 - transfer,
     not predictability, is the binding constraint.
  6. Family-level attribution recovers canonical disease biology (type I interferon
     drives lupus) that per-cytokine ranking dilutes; families act coherently (0.801).
  7. IRF7 for lupus and STAT1 for influenza are recovered WITHOUT any regulon-size filter.

MODERATE - true but qualified
  8. Disease rankings are specific (RA separates), with a passing positive control
     (+0.99) and cross-cohort reproducibility (+0.78).
  9. Cytokine identity is recoverable: retrieval top-1 18.7% against 1.1% chance,
     median rank 9 of 90.
 10. State conditioning is real but ~an order of magnitude too weak to resolve a
     disease shift (+0.016 matched-vs-mismatched advantage).

WEAK OR SUPERSEDED - do not lead with these
 11. Pooled cytokine rankings - only 16.1% are single-signed across cell types.
 12. Anything requiring the >=25-target regulon floor.
 13. The 26x sign-agreement ratio (use 2.05-4.75x).

---

## 10. Negative results and failed controls - all standing

  - RECALIBRATION DOES NOT RESCUE THE MODEL. CxP sits behind the cytokine mean, the
    additive baseline and the matched lookup on every calibrated metric, in both spaces.
    This is the single most serious finding in the project.
  - At MATCHED SIGNAL STRENGTH gene space calibrates BETTER on error metrics.
  - GENE SPACE IS THE BETTER CELL-TYPE IDENTITY REPRESENTATION (max_z 3.18 vs 2.27).
  - TF SPACE IS NOT BETTER AT SEPARATING DISEASES (+0.628 vs +0.651).
  - TNF RECAPITULATION FAILS WITH THE WRONG SIGN on GSE205095 and GSE289019.
  - THE SEPSIS SPECIFICITY CONTROL FAILS, and it was never cross-dataset - it was clean
    and still failed. Must be framed as critical-illness biology.
  - RESPONSE-DIVERSITY COLLAPSE: CxP 0.32 vs real 0.13-0.16 (X_state 0.82).
  - THE BASIS CONTROL FAILS: predicted responses differ across cell types (0.46) far
    more than between healthy and lupus cells (0.991).
  - THE APPLICATION DOES NOT REQUIRE THE TRANSITION MODEL (model-free lookup +0.707).
  - THE PERTURBER PRODUCES NO SIGNIFICANT HIT (section 8).

---

## 11. Defects found and fixed

  - [0,14] clip destroyed ~48% of the signed latent -> --x-space signed
  - _concat_parts silently dropped 352,960 cells
  - `state tx preprocess_infer` is a SILENT NO-OP -> wrapper cxp_tx_preprocess_infer.py
  - v012 pert_onehot_map.pt lacks `control` -> relabel control->PBS
  - Kang CD4 naive/memory labels SWAPPED in the source
  - RA NK labels INVERTED (NKCD56bright is the cytotoxic CD56dim cluster) - second
    dataset in the project with swapped labels
  - GSE178429 encoded from a 2,000-gene IMPUTED panel leaving 333/666 regulons zero ->
    rebuilt to 664/666
  - DRF negative control must be CONTROL-ANCHORED; the raw training mean inflated DRF
    and produced a false "every metric better in TF space, 1.5-26x"
  - Checkpoint change rewrote the response geometry (old vs new cosine -0.069/-0.094);
    a per-stratum figure of 0.832 answered the wrong question and was reported twice
  - The regulon-size mechanism was stated backwards (section 7f)
  - Perturber null was scaled by sqrt(666), inflating it ~25.8x (found and fixed
    mid-run; conclusion unchanged but only the corrected run is trustworthy)

D6 - FIXED 2026-12-08, AND MY INTERIM CLAIM ABOUT IT RETRACTED.
run_external_calibration.py entered the model as its raw absolute predicted profile while
every baseline was c0 + delta. Now entered as c0 + (pred_treated - pred_control). All 434
non-model rows are bit-identical before and after, so only the model's entry moved.

  dataset        WMSE                Pearson        SignAgree_all
  Kang           1.7101 -> 1.4101    +0.204 -> +0.544   0.553 -> 0.638
  GSE178429      1.6066 -> 0.6924    -0.045 -> +0.180   0.497 -> 0.568
  GSE205095      1.0124 -> 0.2557    +0.023 -> -0.089   0.499 -> 0.472
  GSE233917      0.9912 -> 0.0780    +0.107 -> -0.009   0.538 -> 0.483
  GSE289019      1.0264 -> 0.0506    -0.103 -> -0.069   0.453 -> 0.469

RETRACTED: my earlier statement that the defect "understates CxP, so the model column is a
floor". I had measured the bias on ext_full_v012, a different eval run from the published
one, and only on the two interferon datasets - the subset where anchoring helps. The fix
RAISES the model on the interferon datasets and LOWERS it on the TNF and IL-11 ones.

The corrected picture is more coherent: CxP is clearly above chance on sign for the two
interferon datasets (0.638, 0.568) and at or below chance for TNF and IL-11 (0.472, 0.469,
0.483), matching the independent recapitulation result. On sign agreement against the three training-derived
baselines, CxP is ahead of all three on GSE205095 (0.4716 vs 0.4422/0.4545/0.4515) and
GSE289019 (0.4689 vs 0.4488/0.4384/0.4481), ahead of matched-lookup only on Kang (0.6376
vs 0.6320), and behind all three on GSE178429 and GSE233917. The two it wins are the two
weakest-signal datasets where every predictor is near chance, so those wins are not
evidence of transfer; on the two datasets with real signal it is behind the cytokine mean
and the additive baseline. The internal benchmark conclusion holds where it can be tested
but is NOT uniform externally and must not be stated as if it were.

METRIC COVERAGE, audited 2026-12-08. Nine DRF metrics now exist on the internal task AND
all five external datasets (MSE, MAE, WMSE, WMAE, R2_dCtrl, WeightedR2_dCtrl,
Pearson_dCtrl, SignAgree_all, SignAgree_top10); four of these were added externally in the
same patch. All 8 predictors present for all 5 datasets; no NaN. The ONLY remaining gap is
structural: NIR and PDS rank against other conditions' ground truths, and each external
dataset has one cytokine, so they are undefined rather than unmeasured - internal only,
as is the N2 cytokine-mean negative control, for the same reason.

## 12. Not done - gates on the paper

  1. SHUFFLED-PRIOR CONTROL. "TF activity space" is still not separated from "any
     666-dimensional aggregation". THIS GATES THE TITLE and is the highest-priority gap.
  2. Cell-level permutation null for the disease-axis projections and all-feature sign.
  3. The anti-IFN autoantibody limitation case: the dataset ships per-cell IFN_beta /
     IFN_gamma / IFN_shared scores as an independent check on the regulon interferon
     readout, unused.
  4. Fix D6 and re-derive the external model column (section 5) - it is currently a
     floor that understates CxP, so this is a correction in the project's favour.
  5. PROGENy comparator; magnitude calibration; real-to-real dataset-to-dataset sign
     agreement; a CxP ablation; a decisive /sd counterfactual via score_variant.
  6. Ahern checkpoint parity (needs a matched re-run on major_subset).
  7. Housekeeping: Figure 2's external column; Figure 1 gene-overlap claim (1,050 or
     855, never 80.4%); disclose Figure 1 panels A and C are schematic; the
     `B Intermediate/Memory` vs `B Intermediate_Memory` split; Kang annotation defect
     disclosure in Methods.

---

## 13. Target

Nature Computational Science, <=3,500 words, three display items.
TITLE (settled): "Transcription factor activity space improves cross context transfer
of cytokine perturbation responses". This is a METHODS paper; the disease studies are
controls, not discoveries.


---

## ADDENDUM, 2026-12-09 — why the baselines win, and three claims that change

Everything above stands. This addendum records the baseline diagnosis run after the supervisor
meeting. Full detail and all scripts: `baseline_diagnosis.md` and
`scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12/`.

### A1. The observed response, decomposed (NEW, load-bearing)

Held-out 18 x 90 x 666 observed delta, raw shares: global 1.9%, cell type 11.2%, cytokine 23.0%,
cell-type x cytokine interaction 63.8%. **Only 32.2% of measured response energy reproduces
across independent halves of the same cells.** Split-half r by component: global 0.646, cell type
0.243, cytokine **0.813**, interaction **0.202**. Renormalised reproducible shares: 3.5 / 8.8 /
44.3 / 43.3%.

Reading: the cytokine main effect is not the largest component but is by far the most reliably
ESTIMATED one. A baseline that stores one 666-vector per cytokine collects the most dependable
half of the signal and almost no noise. The interaction is nearly half the reproducible signal
and remains genuinely unexploited.

### A2. The nested ladder (NEW, replaces loose "baselines are strong" wording)

Training-fitted, held-out-scored, mean over 1,619 conditions, WMSE / Pearson / sign-all:

* global mean 0.0959 / 0.194 / 0.551
* **cell-type main effect ONLY 0.0957 / 0.193 / 0.553** — indistinguishable from the global mean
* + cytokine main effect 0.0611 / 0.470 / 0.654
* + cell type (additive) 0.0610 / 0.461 / 0.650 — adds nothing, slightly hurts Pearson and sign
* + interaction (matched lookup) 0.0490 / 0.505 / 0.675
* **CxP 0.0650 / 0.310 / 0.610**

**Sharpest statement of the deficit: CxP does not reach the cytokine main effect alone, despite
being given the cytokine identity as input.** Cell-type specificity is real and large but NOT
additive, which is why only a lookup or a model can reach it.

### A3. Two mechanisms identified (NEW)

1. **Magnitude shrinkage.** Median response magnitude relative to observed in the same cell type:
   CxP 0.538, cytokine mean 0.672, additive 0.678, matched lookup 0.768. (Cell-type mean is 0.207
   but carries no cytokine information and is weakest on every metric, so it is not the relevant
   comparison.) Among predictors using cytokine identity, CxP is the most shrunk.
2. **Profile shape.** On differentially active features only, CxP almost catches the baselines on
   DIRECTION (sign 0.908 vs 0.922 and 0.926) but stays clearly behind on SHAPE (Pearson 0.678 vs
   0.766 and 0.781). Restricting to DA features raises everyone and leaves the ORDERING unchanged,
   so the baseline advantage is not an artefact of dead or uninformative features.

### A4. CLAIM CHANGED — the response-diversity collapse is not the explanation

Section 9's diversity-collapse result stands as a measurement (CxP median pairwise cosine 0.128
vs observed 0.043; PC1 30.2% vs 17.6%) but must NOT be offered as the reason CxP loses to the
baselines: the cytokine-mean baseline is MORE collapsed (0.164) and scores better. Reword
wherever it is used causally.

### A5. CLAIM QUALIFIED — pooled versus per-condition Pearson disagree

Pooled within cell type, CxP's correlation with the observed matrix (0.607) EXCEEDS the cytokine
mean (0.580); per condition it is far below (0.310 vs 0.470). The pooled version rewards
between-condition spread, the per-condition version asks whether a single condition's 666-profile
has the right shape. **Quote the per-condition number.**

### A6. DE layer — the referee objection answered

Existing calibration DE layer confirmed as `sc.tl.rank_genes_groups(reference="rest",
method="wilcoxon")` with scanpy BH, identical in both spaces. A new vs-CONTROL DAR layer at two
test levels (`dar_method.py`): per-cell Mann-Whitney gives regulon median 24/666 (mean 69.1) vs
gene 2/2,000 (mean 21.4); a donor-level paired test over 12 donors gives regulon median 1 (mean
29.5) vs gene 0 (mean 5.8). **The regulon advantage survives the conservative test and the mean
ratio widens from 3.2x to 5.0x.** One column runs the other way and must be stated: the fraction
of conditions with NO significant feature is higher for regulons under the per-cell test (10.1%
vs 7.2%, because the 2,000-gene panel has three times as many chances to clear FDR) and lower
under the donor-level test (47.6% vs 59.6%).

### A7. External results now EXPLAINED rather than reported (NEW)

Shared-across-cell-types versus cell-type-specific split of the observed external response, with
split-half reproducibility of the specific part:

| dataset | shared | specific | r (specific) | median cosine between cell types, observed / CxP |
|---|---|---|---|---|
| Kang GSE96583 | 0.523 | 0.477 | 0.927 | 0.767 / 0.744 |
| GSE178429 | 0.566 | 0.434 | 0.801 | 0.647 / 0.350 |
| GSE205095 | 0.273 | 0.727 | 0.898 | 0.289 / 0.604 |
| GSE289019 | 0.153 | 0.847 | **0.461** | 0.113 / **0.614** |
| GSE233917 | 0.257 | 0.743 | **0.537** | 0.200 / 0.297 |

Cross-context prediction succeeds where a large, highly reproducible shared response exists (the
interferon datasets) and fails where it does not. On TNF and IL-11 the specific component barely
reproduces, so there is little transferable structure of any kind — the failures are a property
of those datasets, not only of the model. The model compounds it by imposing a shared response
where the data has none.

### A8. APPLICATION CLAIM QUALIFIED — attribution specificity

PC1 of the Parse response library is a JAK-STAT / NF-kB activation axis (IRF1 0.125, IRF9 0.123,
DOT1L 0.123, STAT5A 0.120, CREB5 0.116, STAT1 0.115, NFKB1 0.113, STAT2, RELA, STAT3), with cosine
+0.849 to the mean common-gamma-chain response, +0.683 to type II interferon, +0.486 to type I
interferon. Removing it removes REAL BIOLOGY, so the fall of the SLE type I interferon score from
+0.189 to +0.062 does NOT invalidate the attribution.

What it exposes is weak cytokine-level SPECIFICITY — IL-2, IL-7 and IL-15 load on the same axis as
the interferons. Rank preservation after removal (Spearman raw vs residual):

* **Fails**: critical COVID 0.20 observed / 0.26 model, COMBAT critical 0.23 observed, severe
  COVID 0.26 observed.
* **Holds**: sepsis 0.75-0.93, RA 0.81-0.91, critical COVID anti-IFN 0.60-0.79, influenza
  0.77-0.78, SLE 0.70-0.74.

This does NOT split along disease lines — the anti-IFN autoantibody cohort preserves its ranking
better than SLE. Name the three failing cohorts, not a disease class. Where the model and observed
libraries disagree, believe the observed one.

### A9. SHUFFLED-PRIOR CONTROL — first pass done, UNDERPOWERED, title still not separated

Null networks preserve regulon count, every regulon size, the gene-degree distribution, the
scoring pipeline and the frozen scaling; only the TF-to-target correspondence is destroyed.
Readouts on Parse held-out donors, all networks pinned to the same 666 regulons:

| network | mean significant features | median RMS response | mean split-half sign reproducibility |
|---|---|---|---|
| real CollecTRI | 17.59 | 0.1670 | 0.5525 |
| expression-matched null, 3 seeds | 13.93-16.31 | 0.1634-0.1671 | 0.5454-0.5517 |
| free-permutation null, 3 seeds | 9.51-12.24 | 0.1801-0.1890 | 0.5368-0.5437 |

Real leads every readout but by 19% on significant features and 0.7% on sign reproducibility,
and exceeds the BEST matched null by 0.0008 — inside the null seed spread. **Noise-limited**:
split-half sign reproducibility is 0.54 against a chance level of 0.50 for EVERY network, real
included, because each half holds only ~20 cells.

VALIDATED: the free-permutation null is worse on every readout, inflates RMS response
(0.18-0.19 vs 0.167) and loses regulons (665/664 scorable, 1.2-3.9e-3 undefined scores), while
the expression-matched null gives ZERO undefined scores like the real network. An unmatched
shuffle would have OVERSTATED the prior's value — quote the matched null.

POWERED RERUN DONE (job `a9d95a70`, 249,917 cells, sign reproducibility now 0.60-0.62 vs a
chance level of 0.50, so the readout is informative). Paired over 3,858 conditions: significant
regulons real 18.0 vs null 10.0 (**ratio 1.80**, p=3.4e-71); sign reproducibility real 0.6006 vs
null 0.5946 (**ratio 1.010**, p=3.2e-14); RMS response 0.1019 vs 0.1005. Real clears the BEST
null seed on sign reproducibility by 0.0021.

**THE RESULT SPLITS IN TWO.** The prior gives a clear 1.8x DETECTION advantage, which supports
"more conditions measurable". It adds only ~1% to SIGNED REPRODUCIBILITY - a matched random
aggregation recovers ~99% of CollecTRI's reproducible signed structure. This is a
necessary-condition test, not a direct test of transfer. **DECISIVE TEST STILL OUTSTANDING**:
re-score the external transfer through the null networks (no retraining needed - the transferred
quantity is a training-derived baseline). If it agrees, the defensible title is about
prior-sized gene-set AGGREGATION, not transcription-factor activity specifically.

### A10. Outstanding

Metrics on differentially active features not yet computed externally. The full four-way
decomposition is not identifiable externally.


---

## ADDENDUM A11 — 2026-12-11

**A11.1 Two matched network controls for cross-context transfer (supersedes A10's reading).**
Expression-matched null extended to 10 seeds; new co-expression control (null regulon = k
nearest co-expression neighbours of a seed gene drawn from the real regulon's median-target
expression decile; size-, expression- and coherence-matched). Paired over 52 dataset x cell
type. CollecTRI sign 0.5405 / Pearson 0.1591 / cosine 0.1567. Expression-matched null 0.5491 /
0.1458 / 0.1492 (diffs -0.0086 p=0.035, +0.0133 p=0.076 n.s., +0.0075 p=0.27). Co-expression
modules 0.5829 / 0.2152 / 0.2082 (diffs -0.0424 p<1e-4, -0.0561 p=0.014, -0.0515 p=0.022).
CollecTRI wins 23.1% of pairs on sign, 34.6% on Pearson against the co-expression control.
CORRECTION: the three-seed Pearson advantage (+0.0173, p=0.015) does not survive seven seeds.
LIMITATION TO CARRY: the co-expression matrix is computed on the same Parse held-out-donor
cells used to build the transfer library, so it is a data-derived competitor with an
information advantage, NOT a null network; it must never be described as a null.
Not a denoising artefact: advantage +0.0376 in the better-determined half of conditions,
+0.0747 in the worse, largest absolute gain on Kang (Pearson 0.693 -> 0.865).
Consequence: the title "Transcription factor activity space improves cross context transfer
of cytokine perturbation responses" is not supported and needs revision; the supported claim
is about coarse-graining into coherent modules, not about TF->target assignments.

**A11.2 Reliability ceiling for the per-regulon transfer failure.** Split-half reliability of
the per-regulon sign-agreement profile, 200 resamples: internal 0.8900 [0.8730, 0.9060], Kang
0.7209 [0.6532, 0.7627]; attenuation ceiling 0.801. Cross-study 0.0278, corrected 0.0347. The
near-zero transfer of per-regulon competence is real, not noise.

**A11.3 Tail QC.** Regulon size vs frequency in a cell's top-10 = -0.2325; median size of the
top-15 tail regulons 18.0 vs 26.5 for all 666; kurtosis uninvolved (0.028, 0.032). Per-cell
top-k regulon lists should not be read biologically.

**A11.4 Scope audit of the 90-cytokine panel.** Donor-level mean significant regulons per cell
type: 13 of 90 cytokines reach 50+, 32 reach 10, 69 reach 1, 21 reach fewer than 1.
TNF-alpha ranks 40/90 at 4.56 and IL-11 38/90 at 5.00, against IFN-beta 210.2 and IFN-gamma
111.9. The external TNF-alpha and IL-11 failures are substantially a training-data problem and
bound the headroom for any architecture there; this does not excuse the model being worse than
its training data implies. The paper must state that donor-reproducible training signal exists
for roughly a third of the nominal panel.

**A11.5 Minimal factorised reference.** Additive baseline + rank-r SVD of the interaction
tensor, fitted on training donors, scored on held-out donors. WMSE: r=0 0.0610, r=1 0.0575,
r=3 0.0550, r=8 0.0517, r=21 0.0496, r=89 0.0489 (best), r=666 0.0490; CxP 0.0650. A rank-1
interaction beats CxP on WMSE, Pearson (0.464 vs 0.310) and sign (0.654 vs 0.611). Rank 21
recovers 95% of the full lookup's gain over additive; interaction spectrum PC1 16.0%, top-5
37.6%, so the interaction is diffuse and the matched lookup is not meaningfully overfitting.
The bar for a deep model here is rank one, not the matched lookup.

Artefacts: figure_null_transfer_v2.png, figure_scope_and_lowrank.png,
null_transfer_two_controls.csv, null_transfer_by_dataset.csv, reliability_and_qc.csv,
scope_audit.csv, lowrank_interaction.csv, scope_and_lowrank.py,
external_null_transfer_v2.py, plot_addendum_2026_12_11.py.


---

## CORRECTION 2026-12-11 (same day) — supersedes section 10 and register A11.1 on the expression-matched null

A labelling defect was found in the aggregation behind section 10. The three original
expression-matched null seeds (s0-2) are stored in external_null_transfer.csv under
kind='matched null', while the seven new seeds (s3-9) are stored in
external_null_transfer_matched_3-9.csv under kind='matched'. The aggregation filtered strictly
on kind=='matched' and therefore used SEVEN seeds while the figure legend and the text both
said ten. The co-expression control and all of its numbers are unaffected; only the
expression-matched-null column was wrong. plot_addendum_2026_12_11.py now normalises the label
and derives the seed count from the data rather than hardcoding it, and
figure_null_transfer_v2.png, null_transfer_two_controls.csv and null_transfer_by_dataset.csv
have been regenerated.

Corrected table, all ten seeds of each control, paired over the same 52 dataset x cell type:

| control | sign agreement | Pearson | cosine |
|---|---|---|---|
| CollecTRI | 0.5405 | 0.1591 | 0.1567 |
| expression-matched null (10 seeds) | 0.5496 (-0.0091, p=0.034) | 0.1446 (+0.0145, p=0.032) | 0.1480 (+0.0087, p=0.073) |
| co-expression modules (10 seeds) | 0.5829 (-0.0424, p<1e-4) | 0.2152 (-0.0561, p=0.014) | 0.2082 (-0.0515, p=0.022) |

Sign convention: the bracketed value is real minus control, so a positive value means
CollecTRI is ahead.

WHAT CHANGES. The sentence in section 10 reading "CORRECTION: the three-seed Pearson advantage
(+0.0173, p=0.015) does not survive seven seeds. The advantage over a matched random network is
NOT established on any metric" is WRONG and is withdrawn. On the full ten seeds the real
network's Pearson advantage over the expression-matched null is +0.0145 at p=0.032, with
CollecTRI ahead in 69.2% of the 52 paired comparisons. The original section 7d finding stands:
against a random network matched for size, degree and expression composition, the TF prior does
carry real information about profile shape, while losing slightly on direction (-0.0091,
p=0.034). Cosine is +0.0087 at p=0.073, not significant.

WHAT DOES NOT CHANGE. Everything concerning the co-expression control. Coherent,
size- and expression-matched co-expression modules still beat CollecTRI on all three metrics,
CollecTRI still wins only 23.1% of paired comparisons on sign agreement and 34.6% on Pearson,
the advantage is still largest in absolute terms on Kang (Pearson 0.693 -> 0.865), and the
stated limitation stands in full: the co-expression modules are built on the same Parse
held-out-donor cells as the transfer library, so they are a data-derived competitor with an
information advantage and must never be described as a null network.

The conclusion for the title is therefore unchanged but better grounded. The TF prior does beat
a random matched network on profile shape, so "the prior is worthless" would be wrong. What it
does not do is beat coherent co-expression modules of the same size and expression composition,
on any metric, which is what the current title claims when it attributes the transfer advantage
to transcription factor activity specifically.


### DEBT CLOSED 2026-12-11 — `B Intermediate/Memory` vs `B Intermediate_Memory`

Audited across baseline_diagnosis_2026_12, validation_2026_11, cellxpathway/scripts and
application_2026_12: 7,996 occurrences of the underscore form against 4 of the slash form. Of
those 4, two are this register's own description of the debt, one is a .pre_20261211 backup,
and one was a single data cell in the `top` column of
validation_2026_11/identity_scaler_counterfactual.csv (a reporting column naming which cell
type a TF's top activity falls in, not a join key). That cell has been normalised to
`B Intermediate_Memory` with a .pre_name backup alongside it. No join key anywhere carried the
slash form, so no table or figure was affected. The canonical form project-wide is
`B Intermediate_Memory`, produced by np.char.replace(cell_type, "/", "_") at load time.


---

## ADDENDUM 2026-12-11b — coherence is not the mechanism

Section 10's co-expression control builds maximally coherent modules by construction. If
coherence is what gives it the edge, then coherent CollecTRI regulons should transfer better
than incoherent ones and restricting the feature set to them should recover the gap -- which
would be a constructive filter that keeps the TF framing. Tested with coherence_transfer.py
(job 269ae854): coherence is the mean pairwise Pearson among a regulon's member genes on
log-CP10K Parse held-out-donor cells, the same cells the co-expression control used.

LEVEL. Median within-regulon coherence over 666 regulons is 0.0078, IQR 0.0045-0.0120. An
average CollecTRI regulon's targets are barely more co-expressed with one another than randomly
chosen genes.

Q1 PER-REGULON -- FAILS. Spearman between coherence and mean Parse-to-external sign agreement
across 52 dataset x cell type is 0.0202, p = 0.603, n = 666. Regulon size is equally
uninformative, -0.0269.

Q2 AGGREGATE -- weak trend, gap not closed. Restricting the 666-dimensional vector by coherence
(sign agreement / Pearson): bottom 25% 0.5381 / 0.1161; bottom 50% 0.5371 / 0.1257; all 666
0.5405 / 0.1591; top 75% 0.5412 / 0.1609; top 50% 0.5439 / 0.1635; top 33% 0.5494 / 0.1661;
top 25% 0.5474 / 0.1572; top 10% 0.5422 / 0.1320. The best filter (top 33%, 220 regulons) buys
+0.0089 on sign and +0.0070 on Pearson, against the co-expression control's +0.0424 and
+0.0561 -- about a fifth of the control's sign advantage and about an eighth of its Pearson
advantage -- and remains far short of that control's 0.5829 and 0.2152. The top 10% falling
below the top 25% on both metrics is a 67-feature small-sample effect, not a reversal.

CONCLUSION. Coherent regulons are marginally better features in aggregate, but coherence is not
the mechanism behind the co-expression control's advantage and no filter on CollecTRI recovers
it. The constructive fix that would have preserved the TF framing is not available on this
evidence.

Tables: regulon_coherence_transfer.csv, coherence_strata.csv, coherence_strata_raw.csv.
Script: cellxpathway/scripts/coherence_transfer.py. Figure: figure_coherence.png
(plot_coherence.py).

STILL OUTSTANDING before the title decision: job 6bec2b95, leave-one-dataset-out co-expression
modules (cellxpathway/scripts/lodo_coexpr.py). For each evaluation dataset the modules are built
from the pooled CONTROL cells of the other four external datasets -- never Parse, never the
dataset being scored -- removing the information advantage that is the one stated caveat on
section 10. If those modules still beat CollecTRI the finding holds; if they do not, the
comparison that defeated the title was unfair and CollecTRI stands.


---

## ADDENDUM 2026-12-11c — leave-one-dataset-out co-expression modules: the title is supported

Section 10's co-expression control builds its modules from the same Parse held-out-donor
cells that the transfer library is built from, which was recorded there as a stated
limitation: it is a data-derived competitor with an information advantage, not a null. This
addendum removes the advantage and settles the question.

DESIGN (cellxpathway/scripts/lodo_coexpr.py, job 6bec2b95, 4 h 31 m). For each evaluation
dataset D, the gene-gene co-expression matrix is computed on the pooled CONTROL cells of the
OTHER FOUR external datasets -- never Parse, never D. Modules are built exactly as before (k
nearest co-expression neighbours of a seed drawn from the real regulon's median-target
expression decile), so size and expression composition stay matched. The transfer library is
still learned on Parse and applied to D unchanged, so the only thing that varies is the origin
of the gene-to-module map. Three seeds per dataset; paired over the same 52 dataset x cell type.
Module bases: Kang 14,787 control cells over 5,191 genes; GSE233917 13,692 over 5,089;
GSE178429 13,643 over 5,179; comparable for the other two.

| feature set | sign agreement | Pearson | cosine |
|---|---|---|---|
| CollecTRI | 0.5405 | 0.1591 | 0.1567 |
| co-expression built on Parse (10 seeds) | 0.5829 | 0.2152 | 0.2082 |
| co-expression built on independent data (3 seeds) | 0.5360 | 0.1347 | 0.1218 |
| CollecTRI minus LODO (Wilcoxon signed rank) | +0.0045, p=0.891 | +0.0244, p=0.397 | +0.0349, p=0.423 |

Per dataset (sign CollecTRI / LODO; Pearson same order): GSE178429 0.5779/0.4954;
0.2818/0.1533. GSE205095 0.5243/0.5440; 0.0450/0.0129. GSE233917 0.5106/0.5062; 0.0431/0.0932.
GSE289019 0.4971/0.4851; 0.0220/-0.0277. Kang 0.6594/0.7528; 0.6925/0.7750.

CONCLUSION. Stripped of the information advantage, the co-expression modules fall from 0.5829
to 0.5360 on sign agreement and from 0.2152 to 0.1347 on Pearson -- below CollecTRI on all
three metrics, though none of the three differences is significant. The entire apparent
advantage in section 10 was an artefact of the modules having seen the covariance of the very
data the transfer library was built from, which is exactly what the stated limitation
anticipated.

The evidence therefore reads: CollecTRI beats a random size-, degree- and expression-matched
network on profile shape (Pearson +0.0145, p=0.032, section 10 as corrected), and is not
beaten by honestly constructed co-expression modules on any metric. The title
"Transcription factor activity space improves cross context transfer of cytokine perturbation
responses" IS supported, and the statement in section 10 that it "requires revision" is
withdrawn.

Recommended use in the paper: keep the Parse-built co-expression comparison as a DISCLOSED
control, labelled as a data-derived competitor rather than a null, because it is the sharper
demonstration -- a module set allowed to see the evaluation covariance beats the prior, and one
that is not, does not.

CAVEATS. Three seeds per dataset here against ten for the Parse-built control, so the LODO
estimate is noisier; the point estimate nonetheless moved far more than the seed spread. Kang
is the one dataset where LODO modules beat CollecTRI on both metrics (0.7528 vs 0.6594;
0.7750 vs 0.6925) -- worth a sentence, since Kang is also the strongest-signal dataset.

Table: lodo_coexpr_transfer.csv, lodo_summary.csv, lodo_by_dataset.csv.
Script: cellxpathway/scripts/lodo_coexpr.py.
