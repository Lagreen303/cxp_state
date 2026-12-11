# Iridis shutdown preparation — audit and transfer plan
Compiled 2026-12-11 ahead of the full Iridis shutdown (2pm Mon 14 Dec to Fri 18 Dec,
all filesets including Research included).

Destination: `pgx` (thinkstationpgx-c053), `~/cxp_archive_2026_12/`.
pgx has a single 1.9 T filesystem with **1019 G free** — "2 TB" is the disk size, not
the free space. pgx can ssh to Iridis passwordlessly and has rsync, so every transfer is
PULLED from pgx under `setsid nohup`, which survives independently of the Iridis login node.
Everything is COPIED, never moved: the Iridis originals stay in place.

## 1. Scratch audit

Total /scratch/lag1e24 = roughly 1.55 T. CxP-related:

| path | size | disposition |
|---|---|---|
| cxp_2026_12/eval_internal | 388 G | pgx, second pass |
| cxp_2026_12/eval_external | 36 G | pgx, second pass (13 G subset already under ddnb) |
| cxp_2026_12/disease | 21 G | pgx, second pass |
| cxp_2026_12/embeddings | 8.3 G | **stray, never migrated** — small files to ddnb, h5ads to pgx |
| cxp_2026_12/capability | 5.9 G | **stray, never migrated** — small files to ddnb, h5ads to pgx |
| cxp_2026_12/{umaps,labels_gse306664,figures_staging,probes_and_patches,tables} | 244 M | already copied to eval_2026_12/meta on 2026-12-10 |
| cxp_harvest_2026_12 | 1.3 G | already copied to eval_2026_12/meta |
| .claude-science/jobs (275 jobs) | 235 M | **stray** — slurm logs are job provenance, copy to ddnb |
| ~20 loose probe/patch .py at scratch root | ~20 K | **stray** — copy to ddnb meta/probes_and_patches |
| state | 54 G | mirrored at scFMs/state; not copied |
| tmp/rootfs-3258268420 | 14 G | container rootfs, not CxP output |
| _pylibs_pptx | 37 M | python-pptx install, regenerable |

NOT MINE TO MOVE, listed only — other projects, roughly 990 G: kitsune 540 G,
AIDA_tmp 255 G, aging-challenge-2026 134 G, SmORFEmbedding 37 G, AI_hackathon25 25 G,
plus AIDA_LOY_status.rds 9.4 G, noncode_v7 2.7 G, huggingface 2.6 G,
AIDA_male_LOY.h5ad 2.4 G, genes.gtf 1.6 G, alphagenome2 592 M.

FINDING ON "outputs landing in scratch when they shouldn't": nothing CxP has been written
to scratch since 2026-12-09. Every output of the 2026-12-10 and 2026-12-11 work went to
ddnb correctly. The only writes after that date are editor caches (.cursor, .cursor-server).
The genuine strays are the four rows marked above, and they predate the 2026-12-03
instruction or were missed by the 2026-12-10 migration.

## 2. ddnb inventory

cxp_state 433 G, cellxpathway 665 G, data 443 G — 1.54 T in total, well over what fits on
pgx, so the curated set is selective. Two large directories are deliberately excluded as
regenerable caches: `outputs/v2/v2_collectri/train/panel_score_cache` (113 G, of which only
checkpoint.pt at 1.1 M and report.json are needed) and `outputs/v2/v2_collectri/panel_scores`
(47 G).

## 3. Priority 1 — the curated set (~76 G)

cxp_state:
  experiments/cxp/figures/validation_2026_11            130 M   tables, figures, scripts, calibration_report.md
  experiments/cxp/figures/baseline_diagnosis_2026_12     49 M   the December diagnosis, all records and scripts
  experiments/cxp/eval_2026_12                           13 G   external CxP and gene pairs, 428 internal result files, meta
  experiments/cxp_evals_2026_12                         242 M
  .../CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012   13 G   V012 checkpoints + eval_best.ckpt
  .../parse_x_state/runs/run_X_state_gene_decoder_allcyto_donor_full_v012  1.7 G  gene-arm comparator
  the repository tree itself (src, scripts, configs, docs)

cellxpathway:
  application_2026_12                                    18 M   handoff bundle
  perturber_2026_12                                     481 K   perturber design + negative result
  resources                                             136 M   collectri.h5, canonical gene table
  configs                                               4.3 M
  outputs/shared/frozen_scaling                         2.3 M   the frozen scaling the whole chain depends on
  outputs/v2/v2_collectri/h5ad_allcyto_donor_full        28 G   Parse CxP train/test inputs
  outputs/v2/v2_collectri/z_cache                       2.4 G   pathway_ids, decoder_weight
  outputs/v2/v2_collectri/train/{checkpoint.pt,report.json}      the fusion VAE checkpoint
  outputs/v2/v2_collectri/{nulls_2026_12,shuffled_prior_2026_12,shuffled_prior_2026_12_powered}  20 M
  outputs/{kang_state,gse178429_state,sle_perez,ahern_covid,combat_state,
           autoab_covid_state,ra_blood_state,gse306664_state}    ~17 G  external and disease encodings and predictions
  project_results_register.md

relocated strays (copied into ddnb first, then carried across with the above):
  eval_2026_12/meta/capability_2026_12, eval_2026_12/meta/embeddings_2026_12   8.6 M
  eval_2026_12/meta/probes_and_patches (loose scratch probes)                  ~20 K
  eval_2026_12/meta/job_logs                                                   235 M

## 4. Priority 2 — the bulk (458 G)

/scratch/lag1e24/cxp_2026_12 in full, to ~/cxp_archive_2026_12/scratch_cxp_2026_12/.
This subsumes eval_internal (388 G), the rest of eval_external, disease, and the h5ads of
embeddings and capability.

Running total 76 + 458 = 534 G against 1019 G free, leaving about 485 G spare.

## 5. Not included, and why

Source datasets under /iridisfs/ddnb/Luke/data (443 G, of which the Parse atlas is 221 G)
are not in either pass. They are public or separately held, and including the Parse atlas
alone would take the total to 755 G. Raise this if you want it carried across as well —
there is room for it, but it roughly doubles the transfer time.
