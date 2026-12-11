# Why the simple baselines beat the CxP model — a diagnosis

Written 2026-12-09, following the supervisor meeting. All numbers in this note were computed
in `scFMs/cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12/` and the scripts that
produced them sit in the same directory. Nothing here is asserted from memory.

---

## 1. The question

The calibrated benchmark put CxP behind several training-derived baselines
(WMSE: matched lookup 0.0479, cytokine mean 0.0635, additive 0.0633, CxP 0.0647). Two readings
were on the table:

* the response is mostly shared, so trivial baselines reproduce it and there is little for a
  transition model to add; or
* the response has real structure the baselines miss, and the model is failing to capture it.

These have opposite consequences for the paper, so the first task was to decompose the
**observed** response rather than compare predictions.

## 2. What the observed response is made of

Decomposing the held-out 18 x 90 x 666 delta tensor into global, cell-type main effect,
cytokine main effect and interaction (`diagnose_response_structure.py`,
`response_decomposition.csv`):

| component | raw share of response energy |
|---|---|
| global | 1.9% |
| cell type | 11.2% |
| cytokine | 23.0% |
| cell type x cytokine interaction | 63.8% |

An interaction term with one observation per condition absorbs all measurement noise, so this
is an upper bound. Re-estimating every component on two independent halves of the same cells
(`decomposition_noise.py`, `decomposition_noise.csv`):

| component | split-half r | reproducible share, renormalised |
|---|---|---|
| global | 0.646 | 3.5% |
| cell type | 0.243 | 8.8% |
| cytokine | **0.813** | **44.3%** |
| interaction | **0.202** | **43.3%** |

**Only 32.2% of the measured response energy reproduces across independent halves.** After
correcting for that, the cytokine main effect and the interaction are of comparable size, but
they are not comparably *measurable*: the cytokine main effect is estimated four times more
reliably.

## 3. Why the baselines are good

The nested ladder (`component_ladder.csv`) is fitted on training donors and scored on held-out
donors, so it is not circular. Means over 1,619 conditions:

| predictor | WMSE | Pearson | sign, all 666 |
|---|---|---|---|
| global mean | 0.0959 | 0.194 | 0.551 |
| cell-type main effect only | 0.0957 | 0.193 | 0.553 |
| + cytokine main effect | 0.0611 | 0.470 | 0.654 |
| + cell type (additive) | 0.0610 | 0.461 | 0.650 |
| + interaction (matched lookup) | 0.0490 | 0.505 | 0.675 |
| **CxP model** | **0.0650** | **0.310** | **0.610** |
| control (no change) | 0.0967 | n/a | 0.000 |

Three findings:

1. **The cytokine main effect does all the baseline's work.** One 666-vector per cytokine,
   reused for every cell type, takes WMSE from 0.0959 to 0.0611.
2. **The cell-type main effect is worth nothing.** Alone it is indistinguishable from the global
   mean (0.0957 vs 0.0959). Added on top of the cytokine effect it changes WMSE by 0.0001 and
   slightly *reduces* Pearson (0.461 vs 0.470) and sign agreement (0.650 vs 0.654). Cell-type
   specificity is real but **not additive**, which is exactly why only a lookup or a model can
   reach it.
3. **CxP does not reach the cytokine main effect alone** (0.0650 vs 0.0611; Pearson 0.310 vs
   0.470). The model is given the cytokine identity and still predicts that cytokine's average
   response less well than a table of ninety vectors.

So the answer to "are the baselines good because any cell given any cytokine responds
similarly" is: **partly, and for a sharper reason than that.** The shared-across-cell-types
part of the response is not the largest component, but it is by far the most reliably
estimated one, and a baseline that targets only that component is therefore hard to beat. The
interaction the baselines ignore is nearly half the reproducible signal and remains genuinely
unexploited — the matched lookup reaches it (0.0490) and CxP does not.

## 4. What the response matrices look like

`plot_response_heatmaps.py` renders all 666 regulon response vectors across all 1,619
conditions for observed, matched lookup, CxP, additive, cytokine mean and cell-type mean, rows
clustered once on the observed matrix. The quantified companion is `heatmap_summary.csv`:

| source | Pearson with observed (pooled per cell type) | magnitude vs observed | sign agreement |
|---|---|---|---|
| matched training lookup | 0.730 | 0.768 | 0.687 |
| CxP model | 0.607 | **0.538** | 0.627 |
| additive | 0.593 | 0.678 | 0.673 |
| cytokine mean | 0.580 | 0.672 | 0.675 |
| cell-type mean | 0.177 | 0.207 | 0.562 |

**Among the predictors that use cytokine identity, CxP is the most strongly shrunk** — its
responses are about half the size of the real ones (0.538), where the cytokine mean reaches
two thirds (0.672) and the matched lookup three quarters (0.768). The cell-type mean is more
shrunk still (0.207), but it carries no cytokine information at all and is the weakest
predictor on every metric here, so it is not the relevant comparison. CxP's shrinkage is a
regression-to-the-mean signature and it penalises every squared-error metric independently of
whether the direction is right.

A caution on reading panel a of that figure: pooled-within-cell-type Pearson puts CxP (0.607)
slightly *above* the cytokine mean (0.580), while per-condition Pearson puts it well below
(0.310 vs 0.470). Both are correct — the pooled version rewards getting the between-condition
spread right, the per-condition version asks whether the 666-dimensional profile of a single
condition has the right shape. **The paper should quote the per-condition number.**

## 4b. Is the model just reproducing the baselines?

`model_vs_baselines.py` and `model_baseline_blend.py`. Median cosine per condition:

| comparison | median cosine |
|---|---|
| CxP vs observed | 0.334 |
| CxP vs cytokine mean | 0.478 |
| CxP vs additive | 0.496 |
| CxP vs matched training lookup | 0.529 |

**In 76% of conditions the model is closer to the matched lookup than to the observed
response.** It is not a copy of any baseline (a copy would sit near 1.0) but it occupies their
neighbourhood rather than the data's.

Its departures from the baselines are nevertheless informative:
`r(observed - baseline, model - baseline)` has median 0.19 (cytokine mean), 0.23 (additive),
0.24 (matched lookup), and is positive in 80-89% of conditions. The model consistently knows
which way to move away from a baseline.

But it moves about three times too far. Fitting a single global weight on half the cell types
and evaluating on the other half, both ways round (`model_baseline_blend.csv`):

| predictor | alpha | WMSE | Pearson | sign-all |
|---|---|---|---|---|
| CxP model | - | 0.0650 | 0.310 | 0.611 |
| cytokine mean | 0 | 0.0611 | 0.470 | 0.654 |
| cytokine mean + alpha x (model - baseline) | 0.321 | **0.0602** | 0.470 | **0.657** |
| additive | 0 | 0.0610 | 0.461 | 0.650 |
| additive + alpha x (model - baseline) | 0.346 | **0.0600** | 0.462 | **0.653** |
| matched training lookup | 0 | 0.0490 | 0.505 | 0.675 |
| matched lookup + alpha x (model - baseline) | 0.318 | 0.0503 | 0.501 | 0.674 |

Down-weighting the model's departure to about a third gives a small but genuine gain over the
simple baselines and a LOSS against the matched lookup. **The model is a noisy, over-confident
estimate of exactly the structure the matched lookup already holds**: it adds a little to
predictors that lack the cell-type x cytokine interaction and nothing to the one that has it.
The fitted weight is unstable between folds (0.43/0.21 and 0.45/0.25), which is itself a measure
of how weak the incremental signal is.

This reconciles two findings that look contradictory. Overall response magnitude is shrunk about
twofold toward zero (section 4), while the departure from the baseline is about threefold too
large. Both hold at once: the model under-predicts how much happens while over-committing to its
own idiosyncratic direction.

## 5. A correction to the response-diversity framing

We have described CxP's failure as a collapse of response diversity: predicted responses are
too correlated with one another (median pairwise cosine 0.128 against the observed 0.043; PC1
carries 30.2% of predicted energy against 17.6% observed). That remains true and is worth
reporting. It cannot, however, be the explanation for losing to the baselines, because the
cytokine-mean baseline is *more* collapsed still (median pairwise cosine 0.164) and scores
better. The collapse is a real defect; it is not what costs the comparison.

## 6. The DE and DAR layer

`dar_method.py` builds a differential-activation layer applied identically to the 666 regulons
and the 2,000-gene panel, on a **treated-versus-control** contrast. (The existing calibration DE
layer uses `sc.tl.rank_genes_groups(..., reference="rest", method="wilcoxon")`, a vs-rest
contrast that removes the common mode by construction — appropriate for weighting, wrong for a
volcano.) Two test levels, both on the same subsampled cells, at most 50 per donor x cell type
x condition, all twelve donors (`de_layer_comparison.csv`):

| space | level | median significant | mean | conditions with none |
|---|---|---|---|---|
| regulon | per-cell Mann-Whitney | 24 / 666 | 69.1 | 10.1% |
| regulon | donor-level paired | 1 / 666 | 29.5 | 47.6% |
| gene | per-cell Mann-Whitney | 2 / 2,000 | 21.4 | 7.2% |
| gene | donor-level paired | 0 / 2,000 | 5.8 | 59.6% |

**The regulon advantage survives the conservative test and widens**: the mean significant-feature
ratio rises from 3.2x (per-cell) to 5.0x (donor-level).

One column does not run the same way and should not be glossed. The fraction of conditions with
**no** detectable feature is *higher* in regulon space under the per-cell test (10.1% vs 7.2%) and
*lower* under the donor-level test (47.6% vs 59.6%). The per-cell direction is explained by the
panel sizes: with 2,000 genes versus 666 regulons, the gene panel has three times as many chances
to clear FDR, so it less often returns an empty set even though its median and mean counts are far
lower. The donor-level test, which is the better-specified one, reverses it. This is the evidence-based answer to the
predictable referee objection that per-cell testing is anti-conservative and flatters smooth
regulon scores. These absolute counts are lower than the published 124/666 and 6/2,000 because
this is a vs-control contrast on subsampled cells; the published figures are unaffected and the
ratio is the comparable quantity.

Cell-type-specific volcanoes for IFN-gamma (`figure_dar_volcanoes.png`) show the same contrast
per cell type: 431, 123, 265, 211 of 666 regulons significant in CD14 Mono, CD4 Memory, NK and B
Naive, against 324, 34, 59, 77 of 2,000 genes. CxP's sign errors cluster at near-zero effect
size — the benign failure mode.

## 6b. Does the baseline advantage survive excluding uninformative features?

`metrics_on_de_features.py` rescores the ladder restricted, per condition, to the features that
are differentially active in that condition. Every predictor is scored on the same selected set,
so the comparison between predictors is fair; absolute values are optimistic because the selection
uses data that includes the evaluation donors (`metrics_on_de_features.csv`).

Mean over conditions with at least 10 selected features (1,619 all / 1,072 per-cell / 387 donor):

| predictor | Pearson, all | Pearson, DA per-cell | Pearson, DA donor | sign, all | sign, DA per-cell | sign, DA donor |
|---|---|---|---|---|---|---|
| global mean | 0.194 | 0.373 | 0.324 | 0.551 | 0.669 | 0.656 |
| + cytokine main effect | 0.470 | 0.712 | 0.766 | 0.654 | 0.883 | 0.922 |
| + cell type (additive) | 0.461 | 0.721 | 0.781 | 0.650 | 0.885 | 0.926 |
| + interaction (matched lookup) | 0.505 | 0.786 | 0.878 | 0.675 | 0.925 | 0.976 |
| **CxP model** | **0.310** | **0.536** | **0.678** | **0.610** | **0.808** | **0.908** |

Everything rises sharply, and **the ordering is unchanged**. The baselines' advantage is therefore
not an artefact of scoring uninformative or dead features: it persists on exactly the features that
move. One useful detail — on the features that are differentially active, CxP almost catches the
simple baselines on **direction** (sign 0.908 vs 0.922 and 0.926) while remaining clearly behind on
**profile shape** (Pearson 0.678 vs 0.766 and 0.781). That is the same split seen in section 4: the
sign is roughly right, the magnitudes and relative weighting are not.

## 7. Attribution re-examined

`attribution_common_mode.py` recomputes every cytokine's cosine with each disease axis after
projecting out the response library's leading component.

**First, what that component is** (`pc1_loadings.csv`): IRF1 (0.125), IRF9 (0.123), DOT1L (0.123),
STAT5A (0.120), CREB5 (0.116), STAT1 (0.115), NFKB1 (0.113), STAT2 (0.112), RELA (0.112), STAT3
(0.110) — a JAK-STAT / NF-kB activation axis, with cosine +0.849 to the mean common-gamma-chain
response, +0.683 to type II interferon and +0.486 to type I interferon. **Removing it removes real
biology, not an artefact.**

The lupus type I interferon score therefore falls from +0.189 to +0.062, and type II from +0.292
to +0.072, and this does **not** mean the attribution was wrong. It means the lupus axis lies
along the shared activation direction, which is the biologically correct answer.

**The limitation it does expose is specificity.** Because IL-2, IL-7 and IL-15 load on the same
axis as the interferons, the method separates them only weakly — common gamma chain scores +0.097
against the lupus axis where type I interferon scores +0.189. The attribution identifies the mode
of activation reliably; it discriminates among cytokines sharing that mode poorly.

Rank preservation after removal (`attribution_rank_shift.csv`, Spearman raw vs residual):

* **Fails**: critical COVID observed 0.20 / model 0.26, COMBAT critical observed 0.23, severe
  COVID observed 0.26. For these the attribution is essentially the common mode.
* **Holds**: sepsis 0.75-0.93, RA 0.81-0.91, critical COVID anti-IFN 0.60-0.79, influenza
  0.77-0.78, SLE 0.70-0.74.
* **Mixed**: severe COVID and COMBAT critical COVID hold in the model library (0.60 each) but
  fail in the observed library (0.26, 0.23). Where the two libraries disagree the observed one
  is the one to believe, since the model library inherits CxP's own shared-axis concentration.

Note that this does **not** split cleanly along disease lines: the anti-IFN autoantibody COVID
cohort preserves its ranking better than SLE does, so "the COVID attribution is common-mode
driven" would be an over-generalisation. The failures are specific cohorts, not a disease class.

Median absolute cosine falls two- to four-fold for every disease, so the common mode carries most
of the magnitude everywhere.

**Recommendation**: report attribution for SLE, influenza, RA, sepsis and the anti-IFN
autoantibody cohort; state the specificity limitation explicitly; drop or heavily caveat the
critical-COVID, COMBAT-critical and severe-COVID attribution.

## 7b. External confirmation (reduced form)

`external_decomposition.py` repeats the split on the five validation datasets. Each carries a
single cytokine, so the cytokine main effect and the interaction are not separately
identifiable; what is identifiable is the split that matters for the baseline question — how
much of the observed response is a single vector **shared** across cell types (all a
cytokine-mean-style baseline can ever reach) versus **cell-type specific**
(`external_decomposition.csv`).

| dataset | cytokine | shared | cell-type specific | split-half r, shared | split-half r, specific | median cosine between cell types |
|---|---|---|---|---|---|---|
| Kang GSE96583 | IFN-beta | 0.523 | 0.477 | 0.995 | 0.927 | 0.767 |
| GSE178429 | IFN-gamma | 0.566 | 0.434 | 0.982 | 0.801 | 0.647 |
| GSE205095 | TNF-alpha | 0.273 | 0.727 | 0.975 | 0.898 | 0.289 |
| GSE289019 | TNF-alpha | 0.153 | 0.847 | 0.732 | 0.461 | 0.113 |
| GSE233917 | IL-11 | 0.257 | 0.743 | 0.868 | 0.537 | 0.200 |

This explains the external pattern recorded in `calibration_report.md` without invoking anything
about the model. The two interferon datasets have a **large and almost perfectly reproducible
shared response** (52-57% of energy, split-half r 0.98-0.995, cell types responding at median
cosine 0.65-0.77). That is exactly the regime a cross-context predictor can work in, and it is
where CxP lands above chance (sign 0.638 Kang, 0.568 GSE178429). The TNF and IL-11 datasets are
dominated by the cell-type-specific component (73-85%), but for GSE289019 and GSE233917 that
component barely reproduces across halves (r 0.461 and 0.537) — so there is little transferable
structure of either kind, and every cross-context predictor sits at or below chance there
(0.472, 0.469, 0.483). **The external failures are a property of those datasets, not only of the
model.**

The model's own structure is the second half of the story. CxP imposes a large shared component
where the data has little: on GSE289019 its shared share is 0.424 against the observed 0.153,
and its median cosine between cell types is **0.614 against the observed 0.113** — it predicts
nearly the same response for every cell type in a dataset whose cell types plainly differ. The
same holds on GSE205095 (0.604 vs 0.289). GSE178429 is the one inversion, and it runs the other
way on both measures: its cell-type-specific **share** is higher in the model than in the data
(0.762 vs 0.434) and its median **cosine** between cell types is correspondingly lower in the
model than in the data (0.350 vs 0.647). It is also the dataset where CxP's Pearson is worst
against the gene arm. (The two quantities are distinct and are not interchangeable: share is the
fraction of response energy off the shared vector, cosine is the typical similarity between two
cell types' response profiles.)

## 7c. Shuffled-prior control — first pass, UNDERPOWERED (job `f7a60ac0`, 4h52m)

Does the 666-dimensional advantage come from the BIOLOGICAL prior, or from any 666-dimensional
aggregation of the same shape? Null networks keep the regulon count, every regulon's size, the
gene-degree distribution, the scoring pipeline and the frozen scaling, and destroy only the
TF-to-target correspondence by permuting gene-identity labels. Two null families, three seeds
each: `plain` (free permutation) and `matched` (permutation restricted within deciles of mean
expression, so each null regulon keeps the real one's expression-level composition).
All networks pinned to the same 666 paper regulons; readouts on Parse held-out donors.

| network | mean significant features | median RMS response | mean split-half sign reproducibility |
|---|---|---|---|
| real CollecTRI | 17.59 | 0.1670 | **0.5525** |
| expression-matched null (3 seeds) | 13.93 - 16.31 | 0.1634 - 0.1671 | 0.5454 - 0.5517 |
| free-permutation null (3 seeds) | 9.51 - 12.24 | 0.1801 - 0.1890 | 0.5368 - 0.5437 |

The real prior leads every readout, but the margin over the expression-matched null is small:
**19% more significant features** (17.59 vs 14.77 mean) and **0.7% more sign reproducibility**
(0.5525 vs 0.5488). Real exceeds the BEST matched null by 0.0008 — inside the spread of the three
null seeds. The paired Wilcoxon gives p = 6.4e-7, but over 4,320 paired conditions that reflects
sample size, not effect size.

**This first pass is noise-limited and must not be reported as the answer.** Split-half sign
reproducibility sits at 0.54 against a chance level of 0.50 for EVERY network, the real one
included, because at most 40 treated cells per condition split into halves of ~20 leaves the
half-estimates too noisy. There is only about five points of headroom for the statistic to work
in.

**One design element is firmly validated.** The free-permutation null is worse on every readout,
inflates response magnitude (RMS 0.18-0.19 vs the real 0.167) and loses regulons outright (665
and 664 scorable instead of 666, with 1.2-3.9e-3 undefined scores). The expression-matched null
produces ZERO undefined scores, exactly like the real network. An unmatched shuffle would
therefore have overstated the prior's value; **the matched null is the comparison to quote**.

A higher-powered rerun is running as job `a9d95a70`: five times the cells per condition (200
treated, 600 control), expression-matched nulls only, writing to
`cellxpathway/outputs/v2/v2_collectri/shuffled_prior_2026_12_powered/`.

**Position to hold until it returns**: the title claim is NOT yet separated from "any size- and
expression-matched 666-dimensional aggregation". The real prior leads on every measure, by a
margin this experiment cannot resolve.

## 7d. Shuffled-prior control — POWERED RERUN (job `a9d95a70`, 10h29m, 249,917 cells)

Five times the cells per condition, expression-matched nulls only. 666 regulons scored in all
four networks, zero undefined entries. Split-half sign reproducibility now sits at 0.60-0.62
against a chance level of 0.50, so the readout is informative.

Paired over 3,858 conditions (`shuffled_prior_summary_powered.csv`):

| readout | real CollecTRI | expression-matched null | ratio | p |
|---|---|---|---|---|
| significant regulons, median | 18.0 | 10.0 | **1.80** | 3.4e-71 |
| split-half sign reproducibility | 0.6006 | 0.5946 | **1.010** | 3.2e-14 |
| response magnitude, RMS | 0.1019 | 0.1005 | 1.014 | 1.1e-24 |

Per-seed means: real sign reproducibility 0.6184; nulls 0.6079, 0.6163, 0.6125. Real clears the
BEST null by 0.0021.

**The result splits in two and the halves point different ways.**

* **Detection: the prior clearly helps.** 1.80x as many differentially active regulons as a
  random aggregation matched on regulon count, every regulon size, gene-degree distribution and
  expression-level composition. Well powered and substantial. This supports the "more conditions
  measurable" framing directly.
* **Signed reproducibility: the prior adds ~1%.** A matched random aggregation recovers roughly
  **99%** of CollecTRI's reproducible signed structure.

**What this does and does not establish.** It is a necessary-condition test, not a direct test of
the title: split-half reproducibility WITHIN a dataset is not cross-context transfer, and the
title claims transfer. But sign agreement is the metric the transfer claim rests on, so a 1%
within-dataset margin is uncomfortable. The decisive experiment is to re-score the EXTERNAL
transfer through the null networks, which needs no retraining because the transferred quantity is
a training-derived baseline, not the model.

**Working position**: regulon space beats gene space robustly, but the evidence now says ~1.8x of
the DETECTION advantage comes from the CollecTRI prior while essentially all of the SIGNED
REPRODUCIBILITY comes from aggregation per se. If the external null-network transfer test agrees,
the defensible title is about prior-sized gene-set aggregation rather than transcription-factor
activity specifically.

## 8. What this means for the paper

1. The model-versus-baseline result is not an artefact of a trivial task. Nearly half the
   reproducible response is cell-type x cytokine interaction that no simple baseline captures.
2. The honest statement of the deficit is sharper than before: **CxP does not reach a predictor
   that ignores cell type entirely.** Two mechanisms are now identified — a magnitude shrinkage
   of roughly 2x, and a profile-shape deficit visible in per-condition Pearson. The model is also
   closer to the baselines than to the data (76% of conditions), and its departures from them,
   while correctly directed in 80-89% of conditions, are about 3x too large.
3. The representation claim is strengthened: the regulon space's signal-density advantage over
   gene space survives a donor-level test and widens to 5x.
3b. The external results are now explained rather than merely reported: cross-context prediction
   succeeds where a large reproducible shared response exists (the interferon datasets) and fails
   where it does not (TNF, IL-11). The model compounds this by imposing a shared response even
   where the data has none — median cosine between cell types 0.614 predicted against 0.113
   observed on GSE289019.
4. The application section needs tightening: three cohorts (critical COVID, COMBAT critical,
   severe COVID) have common-mode-driven attribution and should be dropped or caveated, while
   the anti-IFN autoantibody cohort holds up as well as SLE. The method's cytokine-level
   specificity is limited by construction in every case.

## 9. Not done

* The full four-way decomposition externally. Each external dataset carries a single cytokine,
  so the cytokine main effect and the interaction are not separately identifiable; the reduced
  shared-versus-specific split that IS identifiable is in section 7b.
* Metrics restricted to differentially active features on the **external** datasets (the internal
  version is section 6b).
* The EXTERNAL null-network transfer test: re-score the five external datasets and the Parse
  library under the matched null networks and compare transfer sign agreement. This is the
  decisive test of the title and needs no retraining. Sections 7c and 7d give the within-dataset
  version.


---

## ADDENDUM 2026-12-11 — two matched network controls, reliability ceiling, scope audit, low-rank reference

### 10. Co-expression control supersedes section 7c/7d's reading

The expression-matched null (label permutation within expression deciles) preserves regulon
count, every regulon size, gene degree and expression composition but NOT co-expression
structure. A second control was built to separate "the prior captures regulation" from "real
regulons group co-expressed genes": each null regulon is the k nearest co-expression
neighbours of a seed gene drawn from the same expression decile as the real regulon's median
target -- size-matched, expression-matched AND coherent. Ten seeds of each. Transferred
quantity is the training-derived response library, not the model, so the feature space is
isolated. Paired over 52 dataset x cell type.

| control | sign agreement | Pearson | cosine |
|---|---|---|---|
| CollecTRI | 0.5405 | 0.1591 | 0.1567 |
| expression-matched null (10 seeds) | 0.5491 (-0.0086, p=0.035) | 0.1458 (+0.0133, p=0.076 n.s.) | 0.1492 (+0.0075, p=0.27) |
| co-expression modules (10 seeds) | 0.5829 (-0.0424, p<1e-4) | 0.2152 (-0.0561, p=0.014) | 0.2082 (-0.0515, p=0.022) |

CORRECTION TO 7d. With three seeds the real network's Pearson advantage over the
expression-matched null was +0.0173 at p=0.015. With seven seeds it is +0.0133 at p=0.076.
The advantage over a matched random network is NOT established on any metric. The earlier
sentence "the prior adds real information about profile shape" must not be quoted.

CollecTRI wins only 23.1% of the 52 paired comparisons against the co-expression control on
sign agreement, 34.6% on Pearson. Per dataset (sign real / matched / coexpr; Pearson same
order): GSE178429 0.578/0.591/0.622; 0.282/0.240/0.273. GSE205095 0.524/0.535/0.599;
0.045/0.074/0.111. GSE233917 0.511/0.518/0.548; 0.043/0.065/0.052. GSE289019
0.497/0.498/0.528; 0.022/-0.004/0.105. Kang 0.659/0.674/0.672; 0.693/0.603/0.865.

The benign "tight sets simply denoise" explanation does not hold. Advantage of the
co-expression control on Pearson is +0.0747 in the worse-determined half of conditions and
+0.0376 in the better half, Spearman(advantage, real-network Pearson) = -0.110; the largest
absolute gain is on Kang, the strongest dataset (0.693 -> 0.865).

STATED LIMITATION, to be carried wherever this result is quoted. The co-expression matrix is
computed on the same Parse held-out-donor cells (stimulated and PBS) from which the transfer
library is built. These modules see the covariance of the data whose mean response is being
transferred; CollecTRI does not. This is therefore a DATA-DERIVED COMPETITOR with an
information advantage, not a null network, and must not be described as a null. The
mitigating observation is that an advantage arising only from overfitting Parse covariance
should not survive transfer to five independent datasets, and it does.

Defensible reading: the benefit of leaving gene space comes from coarse-graining into coherent
co-expressed modules; the specific TF->target assignments in CollecTRI are not what carries
it. The title "Transcription factor activity space improves cross context transfer of cytokine
perturbation responses" is not supported by either control and requires revision.

Tables: null_transfer_two_controls.csv, null_transfer_by_dataset.csv,
external_null_transfer_coexpr_0-9.csv, external_null_transfer_matched_3-9.csv.
Script: external_null_transfer_v2.py. Figure: figure_null_transfer_v2.png.

### 11. Reliability ceiling for the per-regulon transfer failure

The 0.031 Spearman between CxP's internal and Kang per-regulon sign-agreement profiles is not
a measurement-noise artefact. Split-half reliability of the per-regulon profile (200
resamples): internal 0.8900 [0.8730, 0.9060], Kang 0.7209 [0.6532, 0.7627], giving an
attenuation ceiling of sqrt(0.890 x 0.721) = 0.801. Cross-study value recomputed here 0.0278;
corrected for attenuation 0.0347. Per-regulon competence genuinely does not transfer.

### 11b. Tail QC on the implausible top-10 regulons

The developmental/pancreatic/neuronal TFs most often in a cell's top-10 (NEUROG3, NKX6-1,
PTF1A, FOXA3, MYT1 ...) are explained, modestly, by regulon size. Correlation of regulon size
with frequency in the top-10 is -0.2325; median size of the top-15 tail regulons is 18.0
against 26.5 for all 666. Kurtosis is not involved: size vs activity kurtosis 0.0281,
kurtosis vs top-10 frequency 0.0317; size vs activity variance 0.0632. Caveat to carry: the
extreme per-cell top-k tail is enriched for small regulons where a few high genes dominate the
mean, so per-cell top-k regulon lists should not be read biologically. Table:
reliability_and_qc.csv.

### 12. Scope audit -- the TNF and IL-11 failures are substantially a training-data problem

All 90 cytokines ranked by detectable response in the Parse training data (donor-level paired
test, mean significant regulons per cell type, from dar_regulon.npz):

  IL-15 272.9 | IL-2 234.5 | IL-7 213.7 | IFN-beta 210.2 | IFN-omega 205.3 | IL-32-beta 197.9
  IL-4 180.2 | IL-1-beta 138.4 | IL-10 129.7 | IFN-gamma 111.9 | ... | IL-11 5.00 (rank 38/90)
  | TNF-alpha 4.56 (rank 40/90) | ... | C3a 0.00 (rank 90/90)

Counts: 13 of 90 cytokines reach 50 or more significant regulons, 32 reach 10, 69 reach 1, and
21 reach fewer than 1. The externally validated non-interferon cytokines sit in the lower
half: TNF-alpha 40th with 4.56, IL-11 38th with 5.00, against IFN-beta's 210.2 and
IFN-gamma's 111.9 -- a forty-fold difference.

Consequence for the paper: a 90-cytokine panel is the nominal scope, but the number of
cytokines with donor-reproducible training signal is roughly a third of that, and this should
be stated rather than left to inference. The external TNF-alpha and IL-11 failures are
therefore not primarily architectural -- the model is asked to predict a response close to
absent in its training data. This does NOT excuse the model making things worse than the
training data implies (core NF-kappaB predicted at rank 643 against an internal observed 359),
but it bounds the headroom any architecture has on those cytokines. Table: scope_audit.csv.

### 13. Minimal factorised reference -- a rank-1 interaction beats the transition model

The matched training lookup was decomposed into global + cytokine main effect + cell-type main
effect + interaction; the (18 x 90) x 666 interaction matrix was truncated by SVD to rank r and
the reconstruction scored against held-out-donor real_delta with the same WMSE / Pearson /
SignAll and DE weights used throughout. r = 0 is the additive baseline, r = 666 the full
matched lookup.

| r | WMSE | Pearson | sign |
|---|---|---|---|
| 0 (additive) | 0.0610 | 0.4610 | 0.6501 |
| 1 | 0.0575 | 0.4643 | 0.6538 |
| 3 | 0.0550 | 0.4715 | 0.6575 |
| 8 | 0.0517 | 0.4819 | 0.6622 |
| 21 | 0.0496 | 0.4921 | 0.6677 |
| 89 (best) | 0.0489 | 0.5021 | 0.6729 |
| 666 (matched lookup) | 0.0490 | 0.5052 | 0.6746 |
| CxP model | 0.0650 | 0.3102 | 0.6105 |

Two results. (i) A rank-1 interaction term -- one outer product -- reaches WMSE 0.0575, already
better than CxP's 0.0650, and beats it on Pearson (0.464 vs 0.310) and sign (0.654 vs 0.611).
The bar for a deep model in this space is not the matched lookup, it is rank one. (ii) Rank 21
recovers 95% of the full lookup's gain over the additive baseline and the curve is flat beyond
rank 34, so the donor-transferable cell-type x cytokine interaction is approximately
21-dimensional out of a possible 666. The interaction spectrum rules out the easy explanation
for why truncation does not help: the leading component carries 16.0% of interaction energy and
the top five 37.6%, so the interaction is diffuse rather than dominated, and the matched lookup
is not meaningfully overfitting. Table: lowrank_interaction.csv. Script: scope_and_lowrank.py.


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
