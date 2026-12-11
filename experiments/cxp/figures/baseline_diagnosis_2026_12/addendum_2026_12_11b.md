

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
