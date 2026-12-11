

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
