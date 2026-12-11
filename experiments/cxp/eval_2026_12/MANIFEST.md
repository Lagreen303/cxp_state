# Scratch migration manifest — 2026-12-10

Iridis `/scratch` is wiped at the shutdown on Monday 14 December. This records what was
copied into `scFMs/cxp_state/experiments/cxp/eval_2026_12/`, what was deliberately left,
and why.

## What the copied files are

`eval_external/cxp/<run>/<dataset>/adata_real.h5ad` and `adata_pred.h5ad` are the external
EVALUATION PAIRS: observed regulon activities and CxP's predictions, row-aligned, one pair
per dataset. Every external number in the paper is computed from them. They lived on
scratch only because the eval jobs wrote there before the ddnb convention was agreed.

## Copied — 13 GB total

| source (scratch) | destination | size | why |
|---|---|---|---|
| `eval_external/cxp/ext_relabel_v2` | `eval_2026_12/eval_external/cxp/` | 222 MB | Kang + GSE178429 pairs behind the published external table |
| `eval_external/cxp/ext_new` | same | 450 MB | GSE205095, GSE289019, GSE233917 pairs |
| `eval_external/cxp/ext_full_v012` | same | 202 MB | a DIFFERENT eval run, different regulon order — kept for provenance, must NOT be substituted |
| `eval_external/cxp/ext_pbs` | same | 220 MB | control-relabelled variant |
| `eval_external/gene/gene_model_ext_v2` | `eval_2026_12/eval_external/gene/` | 6.5 GB | gene-arm external predictions behind the gene calibration |
| `eval_external/gene/gene_external_full_v012`, `gene_external_top666_v012` | same | 2.4 GB | Kang gene-arm predictions, both panels |
| `eval_external/gene/gene_baselines_ext_v2`, `gene_baselines_external` | same | 0.4 MB | gene-arm baseline fits |
| `eval_internal/**` result files only | `eval_2026_12/eval_internal_results/` | 988 MB | 428 CSV/JSON/NPZ/NPY/MD files — every internal metric, directory structure preserved |
| `tables`, `figures_staging`, `probes_and_patches`, `labels_gse306664`, `umaps`, `README.md`, `h5ad_inventory_2026_12.md` | `eval_2026_12/meta/` | 243 MB | tables, staging figures, patch scripts, GSE306664 labels, UMAPs |
| `cxp_harvest_2026_12` | `eval_2026_12/meta/` | 1.3 GB | earlier harvest |

Verified after copy: `ext_new/gse205095/adata_real.h5ad` reads back at (36,972 x 666).

## Deliberately NOT copied

| left on scratch | size | reason |
|---|---|---|
| `eval_internal/gene_2000`, `cxp_pathway_666`, `baselines` h5ad bulk | ~388 GB | per-cell evaluation pairs. The derived metrics (988 MB) ARE copied; the pairs are regenerable from the checkpoints and the atlas, and 388 GB is not a sensible thing to park in the project directory. |
| `eval_external/cxp/ext_cone` | 11 GB | forward-cone intermediates, superseded |
| `eval_external/gene/gene_controls` | 14 GB | regenerable from `controls_gene_internal.npz`, which is already in `validation_2026_11` |
| `disease/perez_sle` | 21 GB | derived from `data/Perez_lupus/Perez_lupus.h5ad`, which is already on ddnb |
| `/scratch/lag1e24/state` | 54 GB | upstream State checkout, mirrored at `scFMs/state` |
| `kitsune` 540 GB, `AIDA_tmp` 255 GB, `aging-challenge-2026` 134 GB, `SmORFEmbedding` 37 GB, `AI_hackathon25` 25 GB | ~990 GB | other projects, not CxP — flagged for the owner to decide, NOT touched |

## Scripts repointed

`SETS` paths were rewritten from `/scratch/lag1e24/cxp_2026_12/eval_external/...` to the new
ddnb location in: `run_external_calibration.py`, `run_external_calibration_gene.py`,
`external_predictor_concordance.py`, `per_regulon_sign.py`, `per_regulon_hits.py`,
`per_regulon_hits_ext.py`, `external_decomposition.py`. Each has a `.pre_ddnb` backup.
A grep for the old scratch path across `validation_2026_11` and `baseline_diagnosis_2026_12`
now returns zero files.

## Still to decide before Monday

The ~990 GB of non-CxP projects on scratch belongs to other work and was not touched.
If any of it matters it needs moving independently of this project.
