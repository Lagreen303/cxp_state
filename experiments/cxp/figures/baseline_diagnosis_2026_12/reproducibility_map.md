# CxP reproducibility map

Compiled 2026-12-11 for the Iridis shutdown. For every reported result it gives the
script that produces it, the inputs that script reads, and where both live in the pgx
archive. Paths below are relative to `~/cxp_archive_2026_12/` on pgx unless stated otherwise;
on Iridis the same layout holds under `/iridisfs/ddnb/Luke/`, except that the fork sits at
`scFMs/cxp_state/` there and at `cxp_state/` in the archive. Every script path listed below
was checked to exist (38 of 38) before this document was written.

## How to re-run anything

1. Scripts expect the `cellxpathway` virtualenv interpreter. On Iridis that was
   `/iridisfs/ddnb/Luke/cellxpathway/.venv/bin/python`; on pgx recreate it from
   `cellxpathway/pyproject.toml` (decoupler, torch, anndata, scanpy, h5py, scipy).
2. Most scripts hardcode `/iridisfs/ddnb/Luke/...`. Point them at the archive by
   editing the path constants at the top, or by creating a symlink:
   `sudo mkdir -p /iridisfs/ddnb && sudo ln -s ~/cxp_archive_2026_12 /iridisfs/ddnb/Luke`.
   The symlink makes every script work unchanged for anything in the curated set.
3. The git history of both repositories is in `repos/*.bundle`; restore with
   `git clone cxp_state.bundle cxp_state`.

## Where things are

| what | path in the archive |
| --- | --- |
| December diagnosis: records, tables, figures, scripts | `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12` |
| Validation set: calibration report, external tables, figures, scripts | `cxp_state/experiments/cxp/figures/validation_2026_11` |
| External and internal evaluation outputs (13 G) | `cxp_state/experiments/cxp/eval_2026_12` |
| Relocated strays: capability, embeddings, scratch probes, 732 job logs | `cxp_state/experiments/cxp/eval_2026_12/meta` |
| V012 CxP checkpoint and its eval | `cxp_state/experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu_full_v012` |
| Gene-arm comparator checkpoint | `cxp_state/experiments/parse_x_state/runs/run_X_state_gene_decoder_allcyto_donor_full_v012` |
| Fusion VAE checkpoint | `cellxpathway/outputs/v2/v2_collectri/train/checkpoint.pt` |
| Parse CxP train/test inputs (28 G) | `cellxpathway/outputs/v2/v2_collectri/h5ad_allcyto_donor_full` |
| CollecTRI prior and gene universe | `cellxpathway/resources` |
| Frozen scaling | `cellxpathway/outputs/shared/frozen_scaling` |
| Null networks (matched, co-expression, LODO) | `cellxpathway/outputs/v2/v2_collectri/nulls_2026_12` |
| Disease and external encodings and predictions | `cellxpathway/outputs/{kang_state,gse178429_state,sle_perez,ahern_covid,combat_state,autoab_covid_state,ra_blood_state,gse306664_state}` |
| Application handoff bundle | `cellxpathway/application_2026_12` |
| Perturber design and negative result | `cellxpathway/perturber_2026_12` |
| Master register of every claim | `cellxpathway/project_results_register.md` |
| Bulk internal eval h5ads (458 G, pass 2) | `scratch_cxp_2026_12/` |
| Git history of both repositories | `repos/cxp_state.bundle, repos/cellxpathway.bundle` |

## The representation: TF activity space resolves signal gene space does not

- **external_drf_all_spaces.csv / figure_external_drf_spaces.png**
  - script: `plot_external_drf_spaces.py` in `cxp_state/experiments/cxp/figures/validation_2026_11`
  - reads: external_drf.csv, external_drf_gene.csv
- **external_calibration_gene.csv, external_drf_gene.csv**
  - script: `run_external_calibration_gene.py` in `cxp_state/experiments/cxp/figures/validation_2026_11`
  - reads: eval_2026_12/eval_external/gene/*, controls_gene_internal.npz
- **all_results_cxp_and_gene_summary.csv**
  - script: `plot_all_results.py` in `cxp_state/experiments/cxp/figures/validation_2026_11`
  - reads: external_calibration.csv + gene equivalents

## Why the baselines win: response decomposition and the component ladder

- **response_decomposition.csv, component_ladder.csv, decomposition_tensors.npz**
  - script: `diagnose_response_structure.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: V012 eval_best.ckpt/.../delta_tensors.npz, cxp_baseline_fits.npz
- **decomposition_noise.csv**
  - script: `decomposition_noise.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: delta_tensors.npz
- **figure_response_decomposition.png, figure_component_ladder.png, figure_heatmap_summary.png,
    figure_dar_volcanoes.png, figure_attribution_revisited.png**
  - script: `plot_baseline_diagnosis.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: the CSVs in the same directory
- **heatmap_summary.csv / figure_response_heatmaps.png**
  - script: `heatmap_summary.py, plot_response_heatmaps.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: delta_tensors.npz, cxp_baseline_fits.npz

## Model versus baselines, and the minimal reference

- **model_vs_baselines.csv**
  - script: `model_vs_baselines.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: delta_tensors.npz, cxp_baseline_fits.npz, de_regulon_internal.npz
- **model_baseline_blend.csv**
  - script: `model_baseline_blend.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: same
- **metrics_on_de_features.csv**
  - script: `metrics_on_de_features.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: de_regulon_internal.npz + the above
- **scope_audit.csv, lowrank_interaction.csv / figure_scope_and_lowrank.png**
  - script: `scope_and_lowrank.py, plot_addendum_2026_12_11.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: dar_regulon.npz, cxp_baseline_fits.npz, delta_tensors.npz

## Differential regulon activity (the DAR layer)

- **dar_regulon.npz, dar_gene.npz, de_layer_comparison.csv**
  - script: `dar_method.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: h5ad_allcyto_donor_full/x_cxp_allcyto_*.h5ad, parse_atlas_state_hvg2000.h5ad
- **volcano_extract.npz**
  - script: `volcano_extract.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: dar_regulon.npz, dar_gene.npz

## Network controls: what the CollecTRI prior contributes

- **shuffled_prior_summary.csv, shuffled_prior_summary_powered.csv**
  - script: `shuffled_prior_control.py, shuffled_prior_control_v2.py` in `cellxpathway/scripts`
  - reads: collectri.h5, frozen scaling, Parse atlas; nulls written to outputs/v2/v2_collectri/shuffled_prior_2026_12*
- **external_null_transfer.csv (real + 3 matched seeds)**
  - script: `external_null_transfer.py` in `cellxpathway/scripts`
  - reads: Parse atlas, the five external h5ads, collectri.h5
- **external_null_transfer_coexpr_0-9.csv, external_null_transfer_matched_3-9.csv**
  - script: `external_null_transfer_v2.py KIND SEED0 SEED1 [--with-real]` in `cellxpathway/scripts`
  - reads: as above; nulls written to outputs/v2/v2_collectri/nulls_2026_12
- **lodo_coexpr_transfer.csv  (THE title-deciding result)**
  - script: `lodo_coexpr.py` in `cellxpathway/scripts`
  - reads: as above; modules built from the pooled control cells of the four other external datasets
- **null_transfer_two_controls.csv, null_transfer_by_dataset.csv / figure_null_transfer_v2.png**
  - script: `plot_addendum_2026_12_11.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: the three external_null_transfer*.csv
- **regulon_coherence_transfer.csv, coherence_strata.csv / figure_coherence.png**
  - script: `coherence_transfer.py` in `cellxpathway/scripts`; `plot_coherence.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: Parse atlas, the five external h5ads, collectri.h5

## Per-regulon behaviour and the reliability ceiling

- **per_regulon_sign_agreement.csv / figure_per_regulon_sign.png, figure_per_regulon_heatmap.png**
  - script: `per_regulon_sign.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: eval_2026_12/eval_external/cxp/*, controls_regulon_internal.npz
- **per_regulon_hits_CD14Mono.csv, per_regulon_hits_CD14Mono_external.csv**
  - script: `per_regulon_hits.py, per_regulon_hits_ext.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: same
- **reliability_and_qc.csv**
  - script: `reliability_and_qc.py` in `cellxpathway/scripts`
  - reads: per-regulon profiles + Parse atlas
- **rank_representation_probe.csv**
  - script: `rank_representation_probe.py` in `cellxpathway/scripts`
  - reads: Parse atlas, the five external h5ads

## External transfer and its decomposition

- **external_calibration.csv, external_drf.csv**
  - script: `run_external_calibration.py` in `cxp_state/experiments/cxp/figures/validation_2026_11`
  - reads: eval_2026_12/eval_external/cxp/*, cxp_baseline_fits.npz
- **external_decomposition.csv / figure_external_decomposition.png**
  - script: `external_decomposition.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: eval_2026_12/eval_external/cxp/*
- **external_predictor_sign_concordance.csv, predictor_concordance_pooled.csv /
    figure_external_predictor_concordance.png**
  - script: `external_predictor_concordance.py, plot_predictor_concordance.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: same

## Attribution and the disease application

- **attribution_common_mode.csv, attribution_family_common_mode.csv, attribution_rank_shift.csv,
    pc1_loadings.csv**
  - script: `attribution_common_mode.py, pc1_identity.py, pc1_loadings.py` in `cxp_state/experiments/cxp/figures/baseline_diagnosis_2026_12`
  - reads: delta_tensors.npz, disease axes from the application bundle
- **disease_axis_projection.csv and the application figures**
  - script: `exp23_disease_axis.py, exp_celltype_breakdown.py,
    exp_tf_family.py, exp_gene_space.py, tf_size_sensitivity.py` in `cellxpathway/scripts`
  - reads: outputs/{sle_perez,ahern_covid,combat_state,autoab_covid_state,ra_blood_state}/v2_collectri/*_x_cxp_raw.h5ad
- **the perturber negative result**
  - script: `cxp_in_silico_perturber.py` in `cellxpathway/scripts`
  - reads: v2_collectri/train/checkpoint.pt, z_cache

## Caveats that travel with these numbers

- The co-expression network control in `external_null_transfer_v2.py` builds its modules from the same Parse held-out-donor cells as the transfer library, so it is a data-derived competitor with an information advantage, not a null. `lodo_coexpr.py` is the version without that advantage, and it is the one that supports the title.
- Raw error metrics (MSE, MAE, WMSE, WMAE) are in the units of their feature space and must never share an axis across TF and gene space; cross-space figures plot DRF.
- Control-baseline sign agreement in gene space is inflated by exactly-zero observed deltas. Quote the density-matched 2.05-4.75x advantage, never 24x or 26x.
- The matched training lookup is excluded from combined results figures by standing decision, though it is still computed.
- `baseline_diagnosis.md` carries two dated corrections to its own earlier text (the seven-versus-ten null seeds, and a ratio applied to two numbers where it held for one). Read the corrections, not only the original sections.
- Per-condition Pearson (CxP 0.310) and pooled-within-cell-type Pearson (0.607) disagree; the per-condition number is the one to quote.
