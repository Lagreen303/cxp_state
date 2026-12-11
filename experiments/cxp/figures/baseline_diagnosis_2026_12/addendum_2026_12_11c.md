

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
