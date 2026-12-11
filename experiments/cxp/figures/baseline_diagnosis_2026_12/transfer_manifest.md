# pgx transfer manifest

Archive: `~/cxp_archive_2026_12/` on pgx (thinkstationpgx-c053), written 2026-12-11
ahead of the Iridis shutdown (2pm Mon 14 Dec to Fri 18 Dec). Everything here was COPIED;
the Iridis originals were left in place.

## Contents

| tree | files | bytes |
| --- | ---: | ---: |
| `cellxpathway` | 1,137 | 46.9 G |
| `cxp_state` | 3,471 | 42.9 G |
| `repos` | 2 | 0.3 G |
| `scratch_cxp_2026_12` | 997 | 457.7 G |
| **total** | **5,607** | **547.8 G** |

## Verification

**Curated set** (4,610 files, 90.1 G) -- `cxp_state`, `cellxpathway`, `repos`.
Verified against Iridis with `rsync -nc`, a full-content checksum comparison of every file on
both sides. **No file content mismatched.** Nineteen entries were flagged and all were
explained: two records pushed to Iridis after the copy began (re-copied in pass 1b), and
seventeen absolute symlinks, since rewritten as relative links inside the archive or had their
targets copied in. sha256 is recorded below for the 4,585 curated files at or under 512 MB;
the full table is in `transfer_manifest.json` beside this file.

**Bulk tree** (997 files, 457.7 G) -- `scratch_cxp_2026_12`.
Transferred with `rsync -a --partial --append-verify` (rsync exit 0). Verified two ways:

- `rsync -rn --itemize-changes` against the Iridis source: rsync returned 0 with no stderr and
  flagged **78 entries, every one of them a "skipping non-regular file" notice**, which is
  what `-r` without `-l` emits for a symlink. The source tree contains exactly 78 symlinks, so
  the counts reconcile and **no regular file differed in size or mtime**.
- A **25-file random sha256 sample** of files over 1 MB, compared byte-for-byte against
  Iridis: **25 compared, 0 mismatches.**

This is deliberately not a full-content comparison of all 458 G: checksumming it on both sides
would have taken longer than the time available before the shutdown. The method is stated
rather than implied.

CORRECTION, recorded because the first attempt produced a false pass. An earlier run of this
verification reported "0 differences" and "0 of 25 mismatches" within one second. Both numbers
were meaningless: the rsync source was missing its `host:` prefix, so it compared the archive
against a nonexistent local path and errored into a suppressed stderr; and `ssh` inside the
sampling loop consumed the remaining file list from stdin after the first iteration. The
figures above come from the corrected run (`~/v2b.sh`, log `~/v2b.log`), which takes 82
seconds and whose counts reconcile against the source.

**Git history.** `repos/cxp_state.bundle` and `repos/cellxpathway.bundle` carry the full
history of both repositories, refreshed after the final commits. A test clone from
`cxp_state.bundle` was verified to restore at `a7f3de1`, the current HEAD on GitHub.

## Dangling symlinks: 54

All 54 sit inside the bulk `scratch_cxp_2026_12` tree and point at pre-reorganisation scratch
locations (`/scratch/lag1e24/{gene_top666,top666_full,top666_full_s30000,baseline_eval,
baseline_eval_gene,xstate_eval,xstate_eval_full,base_full,base_gene_full}`). Every one of those
targets was checked on Iridis and is **already GONE there** -- they were dead before this
transfer, not broken by it. The other 24 symlinks in the tree were rewritten as relative links
that resolve inside the archive. **The curated set has zero dangling links.**


  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/pathway_celltype_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_additive/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_additive/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_no_change/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_no_change/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_celltype_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_celltype_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/pathway_cytokine_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_celltype_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_celltype_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_additive/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_additive/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_cytokine_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_cytokine_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_no_change/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_no_change/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/pathway_no_change/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/pathway_additive/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_cytokine_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_cytokine_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_MODEL/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/top666_MODEL/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_celltype_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_celltype_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_cytokine_mean/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_cytokine_mean/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_MODEL/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_MODEL/adata_real.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_additive/adata_pred.h5ad`
  - `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_additive/adata_real.h5ad`
  - ...and 24 more (full list in the JSON)

## Sample sha256 from the bulk tree

| file | sha256 |
| --- | --- |
| `scratch_cxp_2026_12/capability/cxp_capability/c0/c0_summary.json` | `05d60a0328b51d15c6a4543313664e6b...` |
| `scratch_cxp_2026_12/capability/cxp_capability/c1/c1_interaction_CD8_Memory.npz` | `7971aaf647d52a2890b3fdac65da5778...` |
| `scratch_cxp_2026_12/capability/cxp_capability/c5/c5_scales_holdout_kang.csv` | `10613a82395823f55360ad8c6390f34e...` |
| `scratch_cxp_2026_12/disease/perez_sle/perez_controls/kang_cxp_pred.h5ad` | `4d32c2daf9bbbfd66d8b3747e190a3ab...` |
| `scratch_cxp_2026_12/eval_external/cxp/ext_full_v012/gse178429/sign/permutation_null.npz` | `88ea52e9add8189d00d05630d0a1ebd2...` |
| `scratch_cxp_2026_12/eval_external/cxp/ext_full_v012/kang/sign/permutation_null.npz` | `88ea52e9add8189d00d05630d0a1ebd2...` |
| `scratch_cxp_2026_12/eval_external/cxp/ext_new/gse233917/adata_pred.h5ad` | `d4ab88d157dc5b28e1daaffd4a97b7aa...` |
| `scratch_cxp_2026_12/eval_external/cxp/ext_new/new_external_summary.csv` | `1e7b78457ad4955d8931ccb49f63561d...` |
| `scratch_cxp_2026_12/eval_external/gene/gene_baselines_ext_v2/gse178429_p666/gse178429_gene_baselines_external_per_celltype.csv` | `baec7098aabd7400ee38319533235433...` |
| `scratch_cxp_2026_12/eval_external/gene/gene_baselines_ext_v2/gse205095_p666/gse205095_gene_baselines_external_per_celltype.csv` | `ffeede04f8f6f5dcdd5bc093c065c5d3...` |
| `scratch_cxp_2026_12/eval_external/gene/gene_baselines_ext_v2/gse289019_p666/gse289019_gene_baselines_external_per_celltype.csv` | `03511a89c435d462caf4cc7408a67a9b...` |
| `scratch_cxp_2026_12/eval_external/gene/gene_external/biology/gse178429_gene_module_coverage.csv` | `b47334527ce54bb5fbb3b49c49bf5568...` |
| `scratch_cxp_2026_12/eval_external/gene/gene_external_full_v012/gse178429/gse178429_gene_external_per_celltype.csv` | `738ee5095e2817c9aaa25a29b8599570...` |
| `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_celltype_mean/m/pathway_delta_metrics_per_pathway.csv` | `51033bb8d14ee9882ac7bd48d1bee724...` |
| `scratch_cxp_2026_12/eval_internal/baselines/celleval_sp/gene2000_cytokine_mean/m/pathway_delta_metrics_per_celltype.csv` | `57da8baa4c2171ea0060886068ea2c66...` |
| `scratch_cxp_2026_12/eval_internal/baselines/pc_signagree/work/kang_cxp_input.h5ad` | `cd2e5256bf25545f61dcb9f792c29f4f...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/base_full/score_additive/metrics/pathway_delta_metrics_summary.json` | `35f7b3f3d9091afbebeb0c4cbbe5542c...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/base_full/score_cytokine_mean/metrics/pathway_delta_metrics_per_pathway.csv` | `f6b56d1fc7d9f3afeb9eb106635e1145...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/base_full/score_no_change/sign/sign_concordance_per_pert.csv` | `ffc0a4ea28500a71b21ecbd800eac247...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_celltype_mean/metrics/pathway_delta_metrics_per_celltype.csv` | `67206c019c544d50bd270eb9ce35c3e4...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_celltype_mean/sign/permutation_null.npz` | `c56fab24cc53a78f6ae95d9a8367b281...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full/score_celltype_mean/sign/sign_concordance_summary.json` | `9a5ae2ec825de210818a2254552ea1df...` |
| `scratch_cxp_2026_12/eval_internal/cxp_pathway_666/top666_full_s30000/score_additive/metrics/pathway_delta_metrics_per_pert.csv` | `8e64e2865e17ca318d7c761867070056...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/base_gene_full/score_additive/sign/sign_concordance_per_celltype.csv` | `cb80311e42ed87c3e95f704e6a20cef9...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/base_gene_full/score_celltype_mean/metrics/pathway_delta_metrics_per_pathway.csv` | `2fe432b3eab909426b36361dee84c865...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/base_gene_full/score_cytokine_mean/sign/delta_tensors.npz` | `c6457a652a1f3f89e3bef43481fc3df9...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/gene_top666/eval_no_change/sign_concordance_per_celltype.csv` | `6eb9c43a960379b47328e6f7b8577222...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/xstate_eval/gene_celleval/CD4 Naive_agg_results.csv` | `6247e3786c566d5f5d3d7a708ed3ded6...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/xstate_eval/gene_celleval/NKT_agg_results.csv` | `c52b903dced852136d708afbb2920703...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/xstate_eval/gene_celleval/NK_agg_results.csv` | `b31b3ea2487cc5314d773cfe148c22c4...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/xstate_eval/gene_celleval/Plasmablast_real_de.csv` | `9d78583e65d118136be98c1cc1a74942...` |
| `scratch_cxp_2026_12/eval_internal/gene_2000/xstate_eval/gene_metrics/sign_concordance/cytokine_retrieval_per_celltype.csv` | `70ede99c50171fc55a4701a72f21d2a3...` |
| `scratch_cxp_2026_12/probes_and_patches/loose_scripts/_pp.py` | `6994abc02ce71fb61c9c167a5eafcf40...` |
| `scratch_cxp_2026_12/probes_and_patches/loose_scripts/_pr.py` | `048bed3c838721034f94a845604a59f5...` |
| `scratch_cxp_2026_12/probes_and_patches/probe_dir/probe/_patch_dm.py` | `b91331fb595bc642e13c1c9ede712686...` |
| `scratch_cxp_2026_12/probes_and_patches/probe_dir/probe/cxp_plot_eval_figures.py.prelabel` | `e9e2daa58214469db2b87332b0e6e83a...` |
| `scratch_cxp_2026_12/probes_and_patches/probe_dir/probe/cxp_tx_predict.py.preclipfix` | `9a8c2349ae4eab5bb3df7c1759ea809e...` |
| `scratch_cxp_2026_12/umaps/figure1_all/atlas_gene_label.npy` | `88b60195ee4ed34e44818524c256d4c7...` |
| `scratch_cxp_2026_12/umaps/figure1_all/kang_cxp666_dens.npy` | `45b8dab8e82b6c285f1066ee0c589f4c...` |
| `scratch_cxp_2026_12/umaps/figure1_all/kang_gene_dens.npy` | `7280cbd0c642dfbd345c01d0e25248a5...` |
