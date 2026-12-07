# CxP STATE fork - change log

This tree (`/iridisfs/ddnb/Luke/scFMs/cxp_state`) is a fork of
`/iridisfs/ddnb/Luke/scFMs/state` (arc-state **0.9.31**, git `269b42b`), created
2026-10-28. It adapts STATE's transition model to the CellXpathway (CxP)
representation.

**Convention for this file:** every change to the fork gets an entry below, newest
last, recording the file, the line region, the sha256 before and after, and the
reason. Each install leaves a backup of the immediately-preceding version beside the
file. The upstream tree at `scFMs/state` is never modified; its files are re-hashed
after every write to prove it, so the pristine upstream version of any file is always
recoverable from there regardless of local backups.

> **Backup state as of 2026-10-28 15:30:** only `state_transition.py.prebottleneck`
> is present (= the ReLU-fixed, pre-bottleneck-gate file, `3f0a39f6...`). The `.orig`
> backup created by the ReLU install is **no longer on disk**. To recover the pristine
> upstream file, copy it from
> `scFMs/state/src/state/tx/models/state_transition.py` (`3098f5af14d8db...`).

---

## Why this fork exists

STATE assumes its prediction target is non-negative count data. The CxP target is a
64-d fusion latent centred near zero, with roughly half its mass negative, decoded
posthoc to 666 signed CollecTRI pathway activity scores. Several independent
non-negativity constraints in the upstream code therefore rectify CxP data.

Measured on `experiments/cxp/CollecTRI/run_cxp_v2_collectri/eval_step=20000.ckpt/`
before any fix (517,688 cells x 64 dims):

| file | X min | X max | frac exactly 0 | frac < 0 |
|---|---|---|---|---|
| `adata_pred.h5ad` | 0.0000 | 14.0000 | 0.9588 | 0.0000 |
| `adata_real.h5ad` | 0.0000 | 7.0358 | 0.5113 | 0.0000 |

The ground truth contains zero negative values and 51.13% exact zeros - that 51.13%
is the negative half of the reference, rectified. The prediction is 95.88% zeros and
pinned at the 14.0 ceiling. Both the model and the evaluation path were destroying
the sign of the data.

---

## Changes

### 2026-10-28 - Fork created

rsync from `scFMs/state@269b42b`: 41,715 files, 2.67 GB.
Excluded: `.venv/`, `__pycache__/`, `*.pyc`, `experiments/**`, `lightning_logs/**`,
`cell-eval-outdir/**`. Git history and the uncommitted working tree are preserved.

> **This tree has no `.venv`.** It needs its own editable install. Without one,
> `import state` resolves through the upstream venv to `scFMs/state/src` and you will
> silently run the *unfixed* model while believing you are running this fork.
> Verify with `python -c "import state; print(state.__file__)"` before trusting a run.

### 2026-10-28 - [MODEL] Do not rectify a signed embedding prediction

**File:** `src/state/tx/models/state_transition.py` (ctor ~L202, forward ~L487)
**sha256:** `3098f5af14d8db...3bb3fb9` -> `3f0a39f66f3ac1...9244f492`

Upstream installs `nn.ReLU()` on the model output when
`is_gene_space or self.gene_decoder is None`. With `gene_decoder_bool: false` the
second disjunct is true, so a *signed* latent prediction was rectified - in the
training graph, not just at inference (`training_step` -> `forward` -> energy loss).
The gradient is exactly zero for negative pre-activations, so collapsed coordinates
received no gradient and could not recover.

Changed to `nn.Identity()` unless the module genuinely emits counts, selected by a new
`output_activation` kwarg (`"auto"` | `"relu"` | `"none"`; `"auto"` = rectify only when
`embed_key` is `X_hvg` or `None`). Applied unconditionally in `forward` so training,
validation, test and predict share one definition. `nn.ReLU` and `nn.Identity` are both
parameter-free, so `state_dict` keys are unchanged and existing checkpoints still load.

> No local backup of the pre-ReLU file remains (see the backup note at the top);
> recover it from the upstream tree if needed.

> Retraining is **required**, not optional. Weights were fit under the clamp and the
> negative pre-activations are untrained rather than merely clipped, so swapping in
> `Identity` at inference exposes values that never received gradient.


### 2026-10-28 - [MODEL] Gate off the final_down_then_up rank-8 bottleneck

**File:** `src/state/tx/models/state_transition.py`
**sha256:** `3f0a39f66f3ac1...9244f492` -> `c234c0ed60df88...45fd1699`
**Backup:** `state_transition.py.prebottleneck` (the ReLU-fixed, pre-gate file)

With `output_space: "all"`, forward ran `out_pred = project_out(res_pred) + basal` and then
*replaced* it with `final_down_then_up(out_pred)` = `Linear(64 -> 8) -> GELU -> Linear(8 -> 64)`.
Sized for gene space (~2000 dims -> ~250) that is harmless; on a 64-d latent it caps the entire
prediction at 8 degrees of freedom. New kwarg `use_final_bottleneck` (default **True**, so upstream
behaviour is unchanged) skips both its construction and its application, leaving the latent-space
residual `predicted latent = basal latent + learned shift`, which is the formulation CxP wants.

> Why not `output_space: "embedding"`: that value does **not exist in 0.9.31**. It was added in
> v0.9.30 upstream but this tree predates it functionally - `base.py` documents only 'gene' or
> 'latent', there is no validation block, `_train.py` handles only 'gene' and 'all', and
> `tx/utils/__init__.py` branches on 'gene' alone. Setting it would fall through inconsistently
> rather than be rejected. Hence a code gate rather than a config switch.

### 2026-10-28 - [CONFIG] cxp_sm.yaml and the no-ReLU train arm

**Added:** `src/state/configs/model/cxp_sm.yaml` - `state_sm` plus `output_activation: "none"`
and `use_final_bottleneck: False`.
**Added:** `experiments/cxp/configs/train_v2_collectri_X_cxp_norelu.yaml` - `model: cxp_sm`,
`output_dir` redirected into this fork, `name: run_cxp_v2_collectri_norelu`.
**Added:** `experiments/cxp/configs/train_v2_collectri_X_cxp_norelu_smoke.yaml` - 200-step variant.
**Copied in:** `experiments/cxp/configs/` (13 files) and `experiments/cxp/tomls/` (6 files) from
upstream, which the original fork rsync had excluded.

These keys must live in a model config rather than a `model_kwargs:` block: Hydra runs in struct
mode, so overriding a key absent from `state_sm.yaml` fails with "key not in struct".

The `output_dir` redirect matters - the upstream train config points at an absolute path inside
`scFMs/state`, so training from the fork without changing it would write into the original tree and
could overwrite `run_cxp_v2_collectri`.

### 2026-10-28 - [ENV] This fork has no working venv; runs borrow upstream's

`uv sync` cannot complete on this account: `/home/lag1e24` is over quota
(`Disk quota exceeded (os error 122)`), the fork's repo-local `uv/cache` holds no wheels, and
compute nodes have no outbound network. `uv/pythons` in the fork also carries only cpython-3.13.7
while `.python-version` asks for 3.11.

Until the quota is cleared, runs execute through upstream's `.venv` with
`PYTHONPATH=<fork>/src`, injected by a `uv` shim that translates `uv run X ...` and lives only in
the Slurm job workdir - `scripts/hpc/` is not modified. Verified: `state.__file__` resolves inside
`cxp_state/src`, and `cxp_sm.yaml` is visible to Hydra.

> Caveat: the fork therefore depends on upstream's `.venv` staying as it is. If upstream is ever
> re-synced to a different torch, this fork's runs change underneath it.

### 2026-10-28 - [VALIDATION] 200-step smoke run on the no-ReLU model

`run_cxp_v2_collectri_norelu_smoke`, 1x L4, 400 GB, exit rc=0, no OOM, no traceback.

Lightning module table reported `relu | Identity | 0 params` and contained **no**
`final_down_then_up` entry, confirming both fixes are live in the training graph rather than merely
present in the source.

| step | train_loss | val_loss | grad_norm | compute/batch |
|---|---|---|---|---|
| 49 | 0.1055 | - | 0.0278 | - |
| 99 | 0.1132 | 0.1521 | 0.0642 | 0.280 s |
| 149 | 0.1117 | - | 0.0414 | 0.181 s |
| 199 | 0.0972 | - | 0.0530 | 0.153 s |

Gradient norms stayed at 0.03-0.06, so the unbounded output magnitude that removing the clamp
permits did not cause instability over 200 steps.

A prior attempt at `--mem=64G` was OOM-killed (83.6 GB used, 130% of limit) and then held the
allocation at 0% CPU until the wall clock stopped it. The memory floor is set by
`batch_onehot_map.pkl` (5.2 GB) multiplied across dataloader workers, not by step count: use the
400 GB that `scripts/hpc/run_train_state.sh` requests.


### 2026-10-28 - [UPGRADE] Merged upstream v0.11.1

**Merge commit:** `9d86ddf` (snapshot `d444357`, rollback tag `pre-v0.11.1-upgrade` at `b7f88aa`)
**Version:** 0.9.31 -> 0.11.1. Upstream `state` was merged first (`87d9ed5`).

Five conflicts; resolutions:

- `.gitignore`, `README.md` -> **ours** (the fork ignore file is a superset of upstream's
  except `uv.lock`, which is tracked deliberately).
- `src/state/_cli/_tx/__init__.py` -> hand-merged: kept the best-effort `_predict` guard
  AND restored the `preprocess_infer` import and subcommand registration.
- `src/state/_cli/_tx/_predict.py` -> per-block. Blocks 1-2 take upstream, which
  reimplemented the local `normalize_batch_labels` as `_cli/_tx/_utils.py`
  `normalize_batch_labels(values, batch_size)` plus `get_batch_labels`. Block 3 takes
  **ours**: the local `cfg_batch_col` / `batch_obs_key` lines are consumed by surrounding
  auto-merged code, so upstream's empty side would raise `NameError` at runtime.
- `src/state/tx/models/state_transition.py` -> **rebuilt from upstream v0.11.1** with the
  two CxP edits re-applied, rather than resolving markers. Verified on the new base:
  `torch.nn.Identity()` present (1), `use_final_bottleneck` referenced (4), the old
  `or self.gene_decoder is None` clause absent (0).

> **Upstream deleted `_cli/_tx/_preprocess_infer.py` in v0.11.x** and removed the
> subcommand; control-template construction was folded into `tx infer` (now 999 lines, with
> `--control-pert`, `--celltype-col`, `--batch-col`, `--celltypes`, `--all-perts`,
> `--min-cells`, `--max-cells`). The Kang workflow depends on `preprocess_infer`, so the
> 167-line module was **restored** and re-registered. It imports nothing from `state`
> (argparse, typing, scipy, anndata, numpy only), so it carries forward unchanged.
> Migrating to upstream's reworked `tx infer` remains an open option and would need its own
> validation that control grouping matches.

**`cxp_sm.yaml` regenerated** from the new `state_sm.yaml`. Upstream changed only four keys:
`nb_decoder` removed, `mmd_num_chunks: 1` and `randomize_mmd_chunks: false` added, and
**`bidirectional_attention: false -> true`**. `hidden_dim`, layer counts, heads,
`cell_set_len`, loss and `predict_residual` are unchanged.

> Bidirectional attention is the right inductive bias for an unordered cell set, but it
> means the upgraded model attends differently from the one smoke-tested at `0.9.31`.
> **The 200-step result (val_loss 0.1521 @ step 99) was produced on the OLD base and does
> not transfer** - re-smoke-test before reading anything into it.

**Dependencies** moved: `cell-load >=0.8.3 -> >=0.10.4`, `cell-eval >=0.5.22 -> >=0.8.1`,
`requires-python >=3.10 -> >=3.11`. `scFMs/state` is synced and verified
(arc-state 0.11.1, cell-load 0.10.4, cell-eval 0.8.2, torch 2.8.0, Python 3.11.13;
`state tx` exposes train/predict/infer/preprocess_train/preprocess_infer).
**`cxp_state` has NOT been synced yet.**


---

## Proposed - NOT applied

### [EVAL] Do not clip signed values in the predict path - **PROPOSED, NOT APPLIED**

> Status: patch built and syntax-checked, **not installed**. The fork's
> `_predict.py` is still byte-identical to upstream
> (`b40cb013bc4ae1...2bf2bd4d`). Apply only on explicit instruction.

**File:** `src/state/_cli/_tx/_predict.py` (new `--x-space` arg; clip call ~L473)
**sha256 if applied:** `b40cb013bc4ae1...2bf2bd4d` -> `142cd12b30aca9...1bdbee43`

`clip_anndata_values(adata, max_value=14.0)` was called with `min_value` defaulting to
`0.0`, clipping `.X` of **both** `adata_pred` and `adata_real` to `[0.0, 14.0]`. For a
CxP run `final_X_hvg is None`, so `.X` holds the signed 64-d latent - the floor
rectified the prediction *and* the ground truth, and the ceiling truncated predictions
(observed pinned at exactly 14.0000 against a true max of 7.0358).

Because internal validation runs through `tx predict` while external validation runs
through `tx infer` (which has no clipping of any kind), the two paths treated sign
differently. Internal validation could not detect the ReLU defect: the negative half of
the reference was deleted before any metric saw it.

Replaced with an explicit `--x-space {auto,counts,signed}` switch. `counts` clips to
`[0.0, 14.0]`; `signed` never clips; `auto` (default) picks counts only when a decoded
gene matrix is present. Genuine HVG-counts runs are byte-identical to before. Use
`--x-space signed` if the CxP linear decoder is ever wired in as `gene_decoder`, since
`.X` would then hold the 666-d pathway panel, which is also signed.

> Internal metrics computed before this change are **not comparable** to those after,
> and the existing `eval_*/adata_pred.h5ad` / `adata_real.h5ad` were written after the
> in-place clip, so they hold rectified values and must be regenerated rather than
> rescored.

---

## Known issues not yet addressed

- **Training is ~97.5% dataloader-bound.** Compute is 0.153 s/batch but wall clock is ~6.25 s/step
  (`mfu 0.199-0.579%`). 100k steps is ~154 h at observed throughput versus ~4.3 h at the compute
  rate. Prime suspect: `batch_col: "sample"` yields `batch_onehot_map.pkl` at 5.2 GB (~36k
  categories, so a 36k-wide one-hot per cell, order 1 GB per 64x128 batch) while `cxp_sm.yaml` sets
  both `batch_encoder: False` and `use_batch_token: False` - the model may never read it.
  **Unverified**: confirm against the collated batch and the forward signature before changing.
- **`_predict.py` `[0, 14]` clip is still unpatched here** - see "Proposed - NOT applied" above.
  Internal validation runs through `tx predict`, so its cell-eval numbers rectify both prediction
  and ground truth. Training `val_loss` is computed on raw `forward` output and is unaffected.
  Note this clip is an **upstream** feature (added in v0.9.30), not a local modification, and it is
  still present in 0.11.1 at two call sites.
- **The ReLU bug and the bottleneck both persist in upstream 0.11.1**, so an eventual version
  upgrade will not remove the need for these patches; it would only make `output_space: embedding`
  available as an alternative route to the bottleneck fix.
- **Home quota exceeded** - blocks `uv sync` for this fork (see the ENV entry above).
- **No full-length retrain has been run yet.** The 100k-step arm has not been launched.
- Other rectifications remain in the TX stack, inert while `gene_decoder is None` but live if a
  decoder is ever attached: `decoders.py` `F.relu(decoded_gene + decoded_x)`, and the `nn.ReLU()`
  ending the decoder in `base.py`.
- **`softplus: True` in the model configs does nothing here.** A package-wide grep shows it is read
  only by `pseudobulk.py`; `state_transition.py` never consults it.

---

# 2026-10-30 - First full no-ReLU training run and its evaluation

This section supersedes the "Proposed - NOT applied" block above (the clip fix is now
applied, though in the fork's own eval script rather than in `src/state/`) and the
"No full-length retrain has been run yet" bullet under Known issues.

## ENV - `/iridisfs/ddnb` can no longer create files

`mmlsquota -j ddnb iridisfs` on 2026-10-30: **8,000,458 files** against an 8,500,000
soft / 9,000,000 hard quota, and 32.04 TB against 32.94 TB soft / 33.94 TB hard. Blocks
are not the problem; the fileset has hit its **allocated inode ceiling**, which sits
below the quota and can only be raised by an administrator. Appends and in-place
rewrites of existing files still work; creating any new file anywhere in the fileset
fails with `ENOSPC` ("No space left on device"), including `touch /iridisfs/ddnb`.

Consequences seen in practice, all of which will recur until the ceiling is lifted:

- Slurm jobs whose `#SBATCH --output` points into `ddnb` **fail in seconds with no log
  file at all** (exit code 53). Both queued X_state blocks (2041591, 2041592) died this
  way at 08:57 on 2026-10-30.
- `numba` aborts with `RuntimeError: cannot cache function ...: no locator available`
  because it cannot create `__pycache__` beside the installed package. Redirect with
  `NUMBA_CACHE_DIR`; also set `MPLCONFIGDIR`, `XDG_CACHE_HOME`, `TRITON_CACHE_DIR` and
  `PYTHONDONTWRITEBYTECODE=1`.
- A job that `cd`s into the repo and redirects a log to `./x.log` fails on the redirect.
  Keep the job in its own `/scratch` workdir and call scripts by absolute path.
- GNU `tee` to an unwritable path keeps copying to stdout and exits 1 at the end, so
  under `set -o pipefail` a **successful** python run is reported as a failed job.

File-count shares across the fileset (`du --inodes -x`, 5,376,483 counted): `jlw`
1,555,367 - `affinity` 1,270,939 - `images` 1,146,706 - `Luke` 557,382 - `shared_files`
520,602. Deleting everything under `Luke` would free about 10% of the inodes, so this is
not solvable from this project alone.

## Fix - skip the `[0, 14]` clip for signed embeddings (APPLIED)

**File:** `experiments/cxp/cxp_tx_predict.py` (new `--x-space` arg ~L72; clip block ~L576-600)
**sha256:** `9a8c2349ae4eab...c79a3e84` -> `14ce58ccbb33ab...5d875abbb`
**Backup:** `/scratch/lag1e24/probe/cxp_tx_predict.py.preclipfix`

Applied here rather than in `src/state/_cli/_tx/_predict.py` because this file is the
CxP fork of that module and is what the CxP eval path actually executes; `src/state/`
is left byte-identical to upstream.

Adds `--x-space {auto,counts,signed}`. `auto` (the default) resolves to `signed` when
`final_X_hvg is None and embed_key not in (None, "X_hvg")` - i.e. when `.X` holds the
signed latent - and skips the clip entirely, logging the resulting range. Genuine
counts runs are unchanged.

Confirmed necessary, not theoretical: in the old eval h5ad
(`run_cxp_v2_collectri/eval_step=20000.ckpt/adata_pred.h5ad`) **both** `.X` and
`obsm['X_cxp']` read min 0.0000, max 14.0000, 0.0000 negative - the clip reaches `obsm`
too, because in the embedding branch `adata_pred.obsm[embed_key]` and `.X` are the same
buffer. The posthoc pathway decode reads `obsm[embed_key]` first, so every earlier
pathway-space metric from this pipeline was computed on a rectified prediction.

After the fix, over 1,916,314 cells: `adata_pred.X` min -6.0261 / max 5.8865 /
**52.12%** negative; `adata_real.X` min -7.0112 / max 7.4207 / **52.20%** negative; zero
exact zeros in either. The two negative fractions agreeing to 0.1 pp is the check that
the signed half survived.

## Fix - chunked read in `align_real_pathway_scores` (APPLIED, performance only)

**File:** `experiments/cxp/cxp_collectri_posthoc.py` (~L95-120)
**sha256:** `002e33f2c9c925...8eb61c0dd4` -> `984285f6884dfa...6cda88c66a`
**Backup:** `/scratch/lag1e24/probe/cxp_collectri_posthoc.py.prechunk`

h5py fancy indexing with ~1e6 row indices is pathologically slow: reading 2e4 scattered
rows from `x_cxp_allcyto_test2.h5ad` did not finish inside 60 s, which extrapolates to
many hours for the full 1,916,314-cell val split. When the requested rows cover more
than 5% of the file, the matrix is now read in contiguous 65,536-row blocks and subset
in memory. Output is identical; only the access pattern changes. The original fancy
path is retained for genuinely sparse selections.

## Fix - cell-eval 0.8.x API (APPLIED, and then bypassed - see below)

**File:** `experiments/cxp/cxp_collectri_pathway_celleval.py` (~L84)
**sha256:** `cd0bb5e449fda3...173d176873` -> `9d59114612359f...4192a1888ea7`
**Backup:** `/scratch/lag1e24/probe/cxp_collectri_pathway_celleval.py.prenumthreads`

`MetricsEvaluator.__init__()` dropped `batch_size` and added `num_threads` between
cell-eval 0.5.x and 0.8.x. Now read from the posthoc config (`num_threads`, default -1).

## BLOCKER - cell-eval 0.8.x cannot score signed data at all

With the clip removed, `cxp_collectri_pathway_celleval.py` fails at
`cell_eval/_evaluator.py:476 -> cell_eval/utils.py:68`:

    ValueError: Invalid scale: min value -5.02 is negative.
    Both Natural or Log1p normalized data must have all values >= 0.

That raise is **unconditional**. `guess_is_lognorm(adata, validate=...)` gates only the
upper-threshold check on `validate`; the `min_val < 0` branch fires regardless, and
`allow_discrete=True` does not suppress it (it is consulted only *after* the raise).
There is no flag in 0.8.2 that permits negative input.

The consequence worth recording: **the clip was load-bearing for cell-eval.** The old
pathway cell-eval pipeline only ever cleared this gate because `clip_anndata_values`
had already rectified both matrices. Removing the clip and keeping cell-eval are
mutually exclusive, so pathway-space scoring of a signed readout has to be computed
directly.

### Replacement metrics, faithful to cell-eval's own definitions

Read out of the installed source so the numbers remain comparable in definition:

- pseudobulk = per-perturbation group **mean** (`cell_eval/_types/_anndata.py:134`,
  polars `group_by.mean()`)
- `BulkArrays.perturbation_effect` = `pert_pseudobulk - ctrl_pseudobulk`, **each side
  using its own control** (pred vs pred-control, real vs real-control)
- `pearson_delta` = `pearsonr(pred_effect, real_effect)[0]` across feature dimensions,
  one value per perturbation

New scripts, **staged on `/scratch/lag1e24/cxp_eval/scripts/` and NOT yet in this repo**
because the fileset cannot create files - copy them into `experiments/cxp/` once the
inode ceiling is lifted:

- `cxp_pathway_delta_metrics.py` - decode + `pearson_delta`, `spearman_delta`,
  `cosine_delta`, `mse_delta`, `mae_delta`, `mse`, `mae`, both delta norms, per
  (cell type x perturbation), plus a per-pathway table
- `cxp_sign_concordance.py` - direction-of-effect concordance stratified by effect
  size, 2x2 odds ratios, and a cytokine-label permutation null

## RUN - CxP all-cyto donor holdout, no-ReLU, arc-state 0.11.1

Config `experiments/cxp/configs/train_v2_collectri_X_cxp_allcyto_donor_norelu.yaml`
(`model: cxp_sm`), output `experiments/cxp/CollecTRI/run_cxp_v2_collectri_allcyto_donor_norelu`.
Three chained 12 h blocks on `scavenger_l4`, 1 GPU (the QOS caps GPUs at 1 per job),
12 CPU, 400 G: Slurm **2026132 -> 2026134 -> 2026140**, each ending at its wall with
exit 143 and resuming from `last.ckpt`.

Reached **step 29,349, epoch 31** of a 100,000-step budget. Validation plateaued:

| step | val_loss |
|---|---|
| 9,999 | 0.116324 |
| 11,999 | 0.117109 |
| 13,999 | 0.116753 |
| 15,999 | 0.114850 |
| 21,999 | **0.113354** (best) |
| 23,999 | 0.113517 |
| 25,999 | 0.113481 |
| 27,999 | 0.113379 |

`train_loss` 0.0625 +/- 0.0091 over 369 logged points (max 0.1442), no trend. Training
was stopped at the end of block 3 on that basis.

Two gotchas for anyone reading the run directory:

- **`ckpt_every_n_steps` is inert in 0.11.1.** `tx/utils/__init__.py`
  `get_checkpoint_callbacks` receives it as `_ckpt_every_n_steps` and never uses it,
  creating only a best+last `ModelCheckpoint` (`monitor=val_loss`, `save_top_k=1`,
  `every_n_train_steps=val_freq`). No `step=N.ckpt` files exist, so
  `cxp_collectri_posthoc.resolve_latest_step` - which matches `step=(\d+)\.ckpt` -
  raises; pass `--checkpoint-step` and `--eval-dir` explicitly.
- **Lightning overwrites `metrics.csv` on resume** rather than appending. Steps
  0-8,019 and 17,200-20,048 of this run are unrecoverable from the CSV. Checkpoints are
  unaffected.

`best.ckpt` = global_step **22,000**, epoch 23, `best_model_score` 0.1133539229631424.

## EVAL - internal validation (Parse, held-out donors)

`tx predict` on `best.ckpt` over all **1,916,314** cells of the 18 held-out-donor cell
types, in latent space, clip skipped.

**An eval-side toml is required.** `cxp_tx_predict.py` reads `test_dataloader()` only,
and cell-load routes zeroshot entries marked `"val"` into `val_datasets`
(`perturbation_dataloader.py` ~L909-925), so with the training toml the test split is
empty and the script exits with "No test dataloader found". Copy with the 18
`test2_cxp.*` entries flipped `"val"` -> `"test"`; the subset is identical either way,
since `to_subset_dataset(split, pert_indices, ctrl_indices)` differs only in which list
it lands in. Staged at
`/scratch/lag1e24/cxp_eval/tomls/cxp_nested_v2_collectri_allcyto_donor_evaltest.toml`.

Pathway space, 666 CollecTRI dims, 18 cell types x 90 cytokines = 1,619 pairs. The real
side is Kang/Parse observed pathway scores read from the test h5ad, **not** a decode of
the real latent.

- `pearson_delta` **0.3058** mean / 0.3024 median; `cosine_delta` 0.3249;
  `spearman_delta` 0.2903; `mse_delta` 0.0401; 13.5% of pairs negative
- Range by cell type: CD8 Memory 0.484 and CD4 Memory 0.481 down to pDC 0.020 and
  ILC 0.048
- **Accuracy is a function of control-cell count**: Pearson of mean `pearson_delta`
  against log10(control cells) = **0.9357, p = 1.20e-08** (Spearman on raw counts
  0.8349, p = 1.63e-05); slope 0.153 per decade
- **Magnitude is under-predicted ~2x**: mean predicted/observed `||delta||_2` = 0.5228
  (range 0.3606-0.6832)
- Best cytokines: IFN-beta 0.773, IFN-omega 0.739, IL-15 0.726, IL-2 0.695,
  IFN-gamma 0.680. Worst: IL-9 -0.106, VEGF -0.027, BAFF 0.003, IL-36Ra 0.017

### Direction of effect

Sign agreement between observed and predicted shifts, by |observed shift| stratum:
top 1% **76.7%**, top 5% 74.0%, top 10% **72.4%**, top 25% 69.9%, top 50% 66.4%,
all 666 60.8%. Median 2x2 odds ratio **2.16**; 77.5% of pairs individually significant
by Fisher exact at p < 0.05. Asymmetric: down_recall 0.635 > up_recall 0.554.

### What "chance" means here

A cytokine-label permutation null (320,159 draws) gives `pearson_delta` mean 0.0539,
**SD 0.2498**, p95 0.485 - far wider than the 1/sqrt(665) = 0.039 an independence
assumption would predict, because cytokines genuinely share responses (in CD8 Memory
the real IFN-beta shift correlates 0.915 with predicted IFN-beta but also 0.828 with
IFN-omega and 0.826 with IFN-gamma). On the pooled null the observed mean is only ~1 SD
out, which **understates** the evidence; the paired test is the correct one:

- matched 0.3058 vs own-cell-type mismatched 0.0539, **Wilcoxon p = 3.73e-206**
- 85.7% of pairs beat their own mismatched mean
- as retrieval over 90 candidate cytokines: top-1 **18.7%** (chance 1.1%), top-5 39.6%,
  top-10 51.6%, median rank 9; CD8 Memory top-1 34.4% with median rank 3

Read per-pair values below about 0.25 as not cytokine-specific. Read the aggregate as
real.

## EVAL - external validation (Kang IFN-beta, GSE96583)

`tx infer` on `best.ckpt` over all **28,893** Kang cells, same frozen decoder.
`--batch-col` is irrelevant for this model (`batch_encoder: false` in the run config),
which matters because Kang's `sample` values (`2.1`, `2.2`) are absent from the
1,092-entry Parse batch map and `_infer.py` would otherwise fall back to index 0 for
every cell.

On the 5 cell types with >=150 cells in **both** arms: `pearson_delta` **0.5641** mean /
0.5883 median (range 0.4447-0.6478), top-10% sign agreement **0.8567**. Across all 10
cell types: 0.3191 mean / 0.4580 median.

External therefore **exceeds** internal (0.564 vs 0.306; 0.857 vs 0.724) despite being
zero-shot across dataset, platform and donor set. Consistent with IFN-beta being the
model's strongest cytokine internally and with Kang's response being large
(`||delta||_2` 7.6-17.9 versus 2.1-11.9 internally) and measured over thousands of cells
per arm.

The four failing cell types are **count-limited, not model failures**: CD16 Mono has 6
control cells, CD8 Memory 17 controls against 3,522 stimulated, CD14 Mono 17 stimulated
against 4,416 controls, HSPC 69/52. Spearman between `pearson_delta` and the size of the
smaller arm across the 10 cell types is **0.8207, p = 0.0036**. The imbalance looks like
a consequence of annotating each condition separately in a dataset where interferon
shifts the marker genes - not verified here.

**Magnitude is far worse externally**: predicted/observed `||delta||_2` = **0.1124**
(vs 0.5228 internally). Predicted `||delta||_2` sits at 0.90-1.00 for every
well-populated cell type while observed values are 7.6-10.7, so predictions are close to
constant in magnitude regardless of the true response size. Direction transfers;
scale does not.

## Still open

- Copy the two new metric scripts, the eval-side toml and the posthoc configs from
  `/scratch/lag1e24/cxp_eval/` into `experiments/cxp/` once `ddnb` accepts new files.
  `/scratch` is purge-eligible.
- Nothing has been pushed to GitHub in either repo.
- `last.ckpt` (step 29,349) has not been evaluated; only `best.ckpt` (step 22,000).
- The magnitude shrinkage is unaddressed. A scale calibration on the decoded pathway
  delta, or a loss term that penalises `||delta||` directly, is the obvious next step.
- The X_state arm's two queued blocks died from the inode ceiling and need resubmitting.

---

## 2026-11-02  The `tx infer` output clip, and GSE178429 (IFN-gamma)

### A second clip, in the inference path

Running an independent IFN-gamma dataset surfaced a defect in a code path that had not
been audited. `src/state/_cli/_tx/_infer.py` ends with

```python
def clip_array(arr, min_value: float = 0.0, max_value: float = 14.0) -> None:
    np.clip(arr, min_value, max_value, out=arr)
```

applied to `.X`, to `obsm[pred_key]` and to the counts side-car whenever
`output_space in {"gene", "all"}` (lines 920-936). This is independent of the clip in
`tx predict` that `cxp_tx_predict.py --x-space` already gated. For a signed fusion latent
it sets every negative coordinate to exactly zero before the frozen decoder sees it.

Measured on `obsm['X_cxp']`:

| array | min | max | % negative | % exact zero |
|---|---|---|---|---|
| Kang ground truth | -7.5158 | 9.8879 | 48.71 | 0.00 |
| Kang prediction, clipped | 0.0000 | 8.0529 | 0.00 | 49.09 |
| Kang prediction, signed | -6.7018 | 8.0529 | 49.09 | 0.00 |
| GSE178429 ground truth | -6.8454 | 5.2622 | 49.49 | 0.00 |
| GSE178429 prediction, clipped | 0.0000 | 14.0000 | 0.00 | 96.27 |
| GSE178429 prediction, signed | -6.4591 | 4.5471 | 51.13 | 0.00 |

**Every Kang external number in the 2026-10-30 entry above was computed on a rectified
prediction** and is superseded by the figures below. The internal Parse validation went
through `tx predict` and is unaffected.

### `experiments/cxp/cxp_tx_infer.py`

`clip_array` is a closure inside `run_tx_infer`, so it cannot be replaced by rebinding a
module attribute, and `src/state` is kept byte-identical to upstream. The wrapper
therefore installs a narrowly-scoped guard on `numpy.clip` that is a no-op for exactly
the in-place `[0, 14]` call (`out is a`, scalar bounds equal to 0.0 and 14.0) and
delegates every other call untouched; each suppression is logged. The CLI contract
matches the predict wrapper:

```
--x-space signed    always skip the clip
--x-space counts    upstream behaviour
--x-space auto      (default) skip it when the input --embed-key array has negatives
```

### What the clip cost

`figures/cxp_output_clip_cost.png`, table in `figures/cxp_output_clip_cost.csv`,
latent census in `figures/latent_signedness_census.json`.

Mean over all 10 cell types, clipped -> signed:

| dataset | pearson_delta | sign agree top 10% | pred/real `||delta||_2` |
|---|---|---|---|
| Kang IFN-beta | 0.3191 -> 0.3833 | 0.6418 -> 0.6614 | 0.1356 -> 0.2508 |
| GSE178429 IFN-gamma | **-0.1373 -> 0.1602** | 0.3358 -> 0.5962 | 0.4297 -> 0.3331 |

On Kang the clip degraded the result; on GSE178429 it **inverted** it - every cell type
had a negative `pearson_delta` and the median 2x2 odds ratio was 0.49, i.e. the clipped
prediction is anti-correlated with the observed shift. The two clipped files are not
equally damaged (49% zeros for Kang, 96% for GSE178429), so the difference in severity is
partly the severity of the rectification, not only the dataset. Note the `||delta||_2`
ratio moves the wrong way for GSE178429: clipping inflates pseudobulk distance in a
direction uncorrelated with truth, so a magnitude ratio read without a direction metric
is misleading.

Old outputs are preserved as `kang_external_oldrelu/` and `gse178429_external_oldrelu/`.

### Kang IFN-beta, re-scored from the signed prediction

Five cell types with >=150 cells in both arms: `pearson_delta` **0.6320** mean
(was 0.5641), sign agreement in the top decile **0.8627** (was 0.8567), predicted/observed
`||delta||_2` **0.2293** (was 0.1124). All ten: 0.3833 mean. The count dependence is
unchanged and strong - Spearman between `pearson_delta` and the smaller arm is
**0.8754, p = 0.0009** over the 10 cell types.

The ISG biology check is qualitatively unchanged: STAT1/STAT2/IRF9/IRF7 and IRF1 up in
100% of scored cell types, all five inside the top 5% of 666, median rank 2.5. Magnitude
agreement with the observed shift stays weak, Spearman 0.30 (n = 5, p = 0.62) - no myeloid
cell type survives the >=150 filter in Kang, so the myeloid-over-lymphoid ordering remains
untestable there. ISGF3 magnitude is now 0.218x observed, up from 0.10x.

### GSE178429 IFN-gamma, 8,260 cells, 11 cell types

Ground truth `gse178429_x_cxp_raw.h5ad`; prediction from the same `best.ckpt`
(step 22,000). Arms: CD4 Naive 1053/2661, CD8 Memory 599/966, CD14 Mono 368/1106,
B Naive 110/410, CD4 Memory 115/134, NK 58/154, B Int_Memory 67/44, cDC 43/101,
CD16 Mono 38/206, HSPC 6/20, CD8 Naive 1/0. Three cell types clear >=150 in both arms.

`pearson_delta` **0.2162** on those three (CD14 Mono 0.3994, CD8 Memory 0.1310,
CD4 Naive 0.1181), with sign agreement in the top decile 0.6269 and
predicted/observed `||delta||_2` 0.3635 on the same three. Over all ten cell types
the corresponding values are 0.1602, 0.5962 and 0.3331 - the three figures quoted in
the clip-cost table above. (CORRECTED 2026-11-03: an earlier version of this
paragraph labelled the >=150 subset's 0.6269 and 0.3635 as all-ten values, which
contradicted that table.) Weaker than Parse internal (0.3058 / 0.7241 / 0.5228) and
much weaker than Kang.

**The weakness is not a cell-count artefact.** Spearman between `pearson_delta` and the
smaller arm is **0.0424, p = 0.9074** (Kang: 0.8754, p = 0.0009). CD14 Mono with 368
treated cells is the best cell type; CD4 Naive with 1,053 is among the worst.

### IFN-gamma biology, type-II rubric

`biology_check/` with `--core-tfs STAT1,IRF1 --optional-tfs STAT2,IRF9,IRF7
--magnitude-tfs STAT1,IRF1`. IFN-gamma signals through the STAT1 homodimer (GAF) onto GAS
elements with IRF1 as the canonical primary target; STAT2, IRF9 and IRF7 are type-I
specific and are reported, not required. `cxp_isg_biology_check.py` gained
`--core-tfs / --optional-tfs / --magnitude-tfs / --parse-label / --external-label / --label`
for this; the defaults still reproduce the IFN-beta run exactly.

Established on the observed delta first:

- **Direction** holds in the ground truth - STAT1 and IRF1 both up in all three scored
  cell types (at >=50 cells, 11 of 12 core calls).
- **Rank does not.** In the observed delta the core TFs reach the top 5% of 666 in only
  **1 of 3** scored cell types; median core rank **82**. The signature is top-ranked in
  myeloid cells (CD14 Mono STAT1 18, IRF1 9, IRF7 1; CD16 Mono 52 / 26) and mid-table in
  lymphoid ones (CD4 Naive 141, CD8 Memory 175, NK 155, HSPC 556). This is the expected
  IFNGR biology, not a data defect.
- **Magnitude ordering** in the observed delta is strongly myeloid-dominant: median
  STAT1+IRF1 score 1.0999 myeloid versus **0.1006** lymphoid, a 10.9x separation.

The prediction:

- Direction 100%, IRF1 100%.
- Rank in the top 5% **100%**, median core rank **4.5** - the model places STAT1/IRF1/IRF9
  at ranks 1-6 in every cell type, i.e. it is *more* canonical than the data.
- Magnitude ordering has the right sign but almost no dynamic range: 0.3831 myeloid versus
  0.3306 lymphoid, a **1.16x** separation against the observed 10.9x.
- Cross-cell-type magnitude agreement is good: Spearman **0.806, p = 0.0049** over all 10
  cell types (1.0 over the 3 scored, n = 3).

So for IFN-gamma the model transports the Parse IFN-gamma prototype into every cell type
and overstates how ISG-dominated the lymphoid response is, while still ordering cell types
correctly. The same under-separation appears in Parse itself, where the predicted
myeloid/lymphoid ratio is 1.56x against an observed 1.55x - the Parse training data does
not contain the 10.9x separation that GSE178429 shows.

### Also

- `cxp_sign_concordance.py` crashed on single-perturbation datasets: the label-permutation
  null needs >=2 scorable perturbations per cell type, so `null_sign` was empty and
  `np.quantile` raised `IndexError`. It now reports `null: {n_draws: 0, note: ...}` and
  sets the two z-scores to `null`. This is why the 2026-10-30 Kang run produced per-pert
  CSVs but no `sign_concordance_summary.json`.
- `cxp_plot_eval_figures.py` gained `--only {all,internal,external}`, `--external-label`,
  `--external-figname`, `--count-title` and `--summary-title` so one script renders any
  external dataset with claim-titles that are true of that dataset.
- New: `cxp_plot_clip_cost.py`.

### Still open (carried forward)

- Magnitude calibration remains unaddressed, now measured on two external datasets
  (0.23x Kang, 0.36x GSE178429, 0.52x internal).
- The IFN-gamma myeloid/lymphoid under-separation is a training-data property, not only a
  transport failure; worth checking whether a cell-type-conditioned scale would help.
- `last.ckpt` (step 29,349) still unevaluated.
- Nothing pushed to GitHub in either repo.

---

## 2026-11-03  X_state + gene decoder arm: plateau, and gene-level evaluation

### The arm has plateaued

Validation on `run_X_state_gene_decoder_allcyto_donor_v011`:

| step | val_loss | val/decoder_loss |
|---|---|---|
| 23,999 | 0.02153 | 0.19527 |
| 25,999 | **0.02105** | 0.18635 |
| 27,999 | 0.02319 | 0.23695 |
| 29,999 | 0.02313 | 0.23320 |
| 31,999 | 0.02335 | 0.24324 |
| 33,999 | 0.02456 | 0.24340 |
| 35,999 | 0.02210 | 0.20538 |

Nothing has beaten step 25,999 in ~11,450 steps while training loss keeps falling
(0.0088 over the last 20 logged points), i.e. the gap is widening. `best.ckpt` is
still global_step 24,000 / epoch 25 with `best_model_score` 0.0215, written
1 Nov 19:31 - the callback never adopted the better 0.02105, the anomaly first
recorded on 2026-11-01 and still unexplained. The step-25,999 weights no longer
exist: `ckpt_every_n_steps` is ignored in 0.11.1, so only `best` and `last` are
written. The window above starts at 22,049 because Lightning truncates
`metrics.csv` on every resume and the archive patch only landed on 1 Nov.

### Prediction

`experiments/cxp/tomls/nested_X_state_allcyto_donor_evaltest.toml` is the training
toml with the 18 zeroshot entries moved from `"val"` to `"test"`; arc-state routes
zeroshot `"val"` into `val_datasets`, so `tx predict` would otherwise see nothing.

Run on `best.ckpt`, 1,916,314 cells x 2,000 genes, ~33 min on one L4, staged to
`/scratch` because each h5ad is 31.27 GB. Used `--x-space signed` rather than
`auto`: the gene decoder already applies a ReLU, and predicted `.X` tops out at
9.4163 (observed 4.9166), so the `[0, 14]` clip is verifiably a no-op in gene
space, while `signed` keeps the 2,058-d `X_state` head in `obsm` unrectified
(pred 50.74% negative, real 50.64%). Census in `gene_eval_best.ckpt/xstate_predict_census.json`.

**Bug found:** `tx predict` writes `adata_{pred,real}` with no `var`, so their
`var_names` are `'0'..'1999'`. The first biology run matched zero genes for that
reason alone. `cxp_pathway_delta_metrics.py` (config key `var_dims_pkl`) and
`cxp_sign_concordance.py` (`--var-names-pkl`) now restore symbols from
`var_dims.pkl`. Any earlier analysis reading feature labels out of those files was
reading positions.

### Gene-level metrics

Same definitions as the CxP arm (`space: gene` in the posthoc config makes the
metrics script read `.X` instead of decoding a latent; all pseudobulk means
accumulate in float64 from a float32 source so a 1.9M x 2,000 matrix fits).

1,619 pairs over 2,000 genes: `pearson_delta` **0.1620** mean / 0.0855 median -
strongly right-skewed, so a minority of cytokines carry it; `spearman_delta`
0.0566; `cosine_delta` 0.1624. Per cell type 0.339 (CD8 Naive) to 0.011
(Plasmablast).

**Direction is near chance.** Sign agreement top 1% 0.5891, top 5% 0.5521,
top 10% **0.5390**, all genes 0.5670, against a 320,159-draw label-permutation
null at 0.4956 - z = 0.34. The CxP latent arm reaches 0.7241 against its own null
of 0.5417. Strong asymmetry: `up_recall` 0.4087 vs `down_recall` 0.8021. The 2x2
association is still real (median odds ratio 2.81, 99.4% of pairs Fisher p<0.05).

**Amplitude runs opposite to the CxP arm.** Predicted/observed `||delta||_2`
median **1.53** here against **0.51** for CxP - overshoot rather than compression,
in 17 of 18 cell types.

### cell-eval

Gene space is non-negative log1p, so the full `MetricsEvaluator` profile runs
natively - impossible for the CxP arm, where `guess_is_lognorm` rejects signed
scores outright. Means over 18 cell types: `pearson_delta` **0.16188**, which
matches the hand-rolled 0.16197 and so confirms the reimplementation of cell-eval's
definitions used for the CxP arm was faithful.

DE metrics are weak: `overlap_at_50` 0.0464, `overlap_at_100` 0.0628,
`precision_at_100` 0.0706, `de_spearman_lfc_sig` 0.1502, `de_direction_match`
0.6168, `de_sig_genes_recall` 0.4672, `roc_auc` 0.7865, `pr_auc` 0.1999. Most
telling: `de_nsig_counts_real` 70.5 against `de_nsig_counts_pred` **212.0** - the
model calls roughly three times as many genes differentially expressed as reality
does, the same story as the amplitude overshoot.

### Cytokine retrieval - a measurement convention that matters

Retrieval is asymmetric and both conventions appear in the literature, so
`cxp_gene_cytokine_retrieval.py` now reports both and the arms are scored by one
script. Chance top-1 is 1.11%.

| | CxP latent | X_state gene |
|---|---|---|
| top-1 / top-5, observed-query | 0.1870 / 0.3957 | 0.1309 / 0.3211 |
| median rank, observed-query | 7.0 | 11.5 |
| top-1 / top-5, predicted-query | 0.1266 / 0.2970 | 0.0834 / 0.1766 |
| median rank, predicted-query | 12.25 | 29.0 |

The 18.7% quoted for the CxP arm since 2026-10-30 is the observed-query value and
is correct. An earlier cross-arm sentence in this session compared the gene arm's
predicted-query number against it and overstated the gap; the like-for-like
comparison is 0.1870 vs 0.1309.

### ISG biology in gene space

`cxp_isg_gene_biology_check.py` drops the regulon layer and tests the ISGs
directly. **Coverage is the main caveat and it is poor:** of the canonical modules
only **3 of 18** type-I genes (ISG15, IFIT3, RSAD2) and **7 of 17** type-II genes
(CXCL9, CXCL10, CXCL11, IDO1, CIITA, WARS1, ANKRD22) exist in the 2,000-HVG panel.
**STAT1 and IRF1 are absent from the panel entirely.** For a cytokine perturbation
atlas that is a surprising gene selection and is worth tracing: if the 2,000 came
from a generic reference rather than from this dataset, the model is being asked
to predict a gene space that excludes the experiment's strongest signal.

Scored on the 13 cell types with >=150 cells in both arms:

- **IFN-beta (3 genes).** Observed: direction 100% per gene, module mean up in all
  13, median rank 3 of 2,000, 100% inside the top 5%. Predicted: 100% / 100%,
  median rank 4. Agreement Spearman **0.874** (p = 9.5e-05, n = 13), 0.746 over all
  18. Shrinkage pred/obs 1.07, i.e. none.
- **IFN-gamma (7 genes).** Observed: direction 92.3% per gene, module mean up in
  all 13, median rank 92, only 52.7% in the top 5%. Predicted: 95.6%, median rank
  142, 39.6% in top 5%. Agreement Spearman **0.973** (p = 2.6e-08), 0.874 over all
  18. Shrinkage 1.15.
- **The myeloid-over-lymphoid ordering is reproduced**, which is exactly what the
  CxP latent arm flattened: observed myeloid median 0.629 vs lymphoid 0.023 (27x),
  predicted 0.590 vs 0.031 (19x), `all_myeloid > all_lymphoid` true on both sides.
  The CxP arm gave 1.16x on an observed 10.9x.

### Reading of the two arms

They fail in opposite directions and are not redundant. The latent arm ranks and
signs well (sign top-10% 0.724, retrieval top-1 0.187) but compresses amplitude to
0.51x and, for IFN-gamma, flattens the myeloid/lymphoid contrast. The gene arm is
near chance on per-gene direction (0.539 against a 0.496 null) and calls 3x too
many DE genes, but preserves response amplitude (1.53x) and reproduces the
cell-type ordering of the interferon response almost exactly. Neither is a
drop-in replacement for the other.

### Why the pathway conversion was parked

Converting the gene output into the 666 CollecTRI scores was planned and dropped
after measurement. The observed scores already exist and are directly usable -
`x_state_allcyto_test2.h5ad` and `x_cxp_allcyto_test2.h5ad` hold the same
1,916,314 cells in the same order, `obs_names` identical and
cytokine/cell_type/donor/sample matching row-for-row. The obstacle is the gene
support: CollecTRI spans 6,609 genes, of which 6,337 are in the 18,541-gene
protein-coding universe the 666 scores are built on but only **560** are among the
2,000 HVGs. Median member coverage per regulon is **96.3%** against **13.0%**;
6 regulons clear the pipeline's own `min_member_coverage: 0.5`, 101 reach 25%,
and 82 have no members at all. Scores computed from the HVGs are therefore a
different quantity, and the ISG-coverage result above shows the loss is not mere
dilution - the responsive genes themselves are mostly missing.

The go/no-go test if this is revisited, which needs no prediction and only data on
disk: score the OBSERVED 2,000-gene matrix with the identical
`PathwayScoreTorch` and correlate against the existing observed 666 scores per
cell type, as a function of members-present. That is the ceiling any 2,000-gene
prediction can reach. Table in `gene_eval_best.ckpt/collectri_hvg2000_coverage.csv`.

Note for the record: the `0.5` universe-coverage rule alone selects 1,165
regulons, not 666. The 666 panel is a strict subset, so a further selection
criterion was applied when it was built that has not been identified here.

### Where things are

Under `runs/run_X_state_gene_decoder_allcyto_donor_v011/`:

- `gene_eval_best.ckpt/` (621 MB) - metrics CSVs and summaries, `sign_concordance/`
  with `delta_tensors.npz` and `permutation_null.npz`, `biology_check/`,
  `celleval/` (533 MB of per-cell-type DE tables), the coverage and alignment
  reports and the prediction census
- `figures/` - `ifnb_isg_gene_biology_check.png`, `ifng_isg_gene_biology_check.png`,
  `cxp_vs_xstate_arms.png` + `.csv`
- `REGENERATE_gene_eval.md` - the exact five-stage command sequence, including why
  `--x-space signed` and `--var-names-pkl` are required

New or changed in `experiments/cxp/`: `cxp_isg_gene_biology_check.py`,
`cxp_gene_celleval.py`, `cxp_gene_cytokine_retrieval.py`,
`cxp_plot_arms_comparison.py`, `configs/cxp_posthoc_xstate_gene_allcyto_donor.yaml`,
`tomls/nested_X_state_allcyto_donor_evaltest.toml`, plus the gene-space mode in
`cxp_pathway_delta_metrics.py` and the `--pred-h5ad/--real-h5ad/--var-names-pkl`
options in `cxp_sign_concordance.py` (both inert for the existing pathway path).

The two 31 GB prediction h5ads deliberately stay on `/scratch` and are regenerated
by step 1 of the recipe in ~33 min.

### Still open

- Stop or extend the X_state arm: 2091138 is the last queued block and validation
  has not improved in ~11,450 steps.
- Trace how the 2,000 HVGs were selected; the ISG absences make the panel itself
  the prime suspect for the weak per-gene results.
- External validation for this arm (Kang, GSE178429) is deferred, not ruled out -
  it needs a pretrained STATE SE checkpoint, adequate HVG overlap with each
  external gene set, and the SE embedding transferring across platforms.
- Amplitude is miscalibrated in both arms, in opposite directions.
- Nothing pushed to GitHub in either repo.


---

## 2026-12-01 - CxP pathway-space simple baselines (evaluation only, no model change)

Added at supervisory request: simple baselines computed **in the 666-regulon
CollecTRI activity space**, so that the CxP transition model is compared against
like-for-like alternatives in its own representation rather than only against
gene-space methods. No file under `src/state` was touched; this is evaluation
tooling only.

**New scripts** (all in `experiments/cxp/figures/validation_2026_11/`):

| file | role |
|---|---|
| `fit_cxp_baselines.py` | fits the baselines on internal TRAINING donors only |
| `score_cxp_baselines.py` | scores them against observed deltas, internal + 5 external |
| `aggregate_cxp_baselines.py` | per-cell-type aggregate for plotting |
| `plot_cxp_baselines.py` | renders both comparison figures |
| `plot_regulon_spread.py` | renders the three-panel regulon score distribution figure |

**Fitting data.** `outputs/v2/v2_collectri/h5ad_allcyto_donor_full/x_cxp_allcyto_train2.h5ad`,
whose `.X` is the 666 CollecTRI scores (`obsm['X_cxp']` is the 64-d fusion latent and is
NOT used here). All 7,762,273 training cells, 9 donors, 18 cell types, 90 cytokines plus
the `PBS` control. The regulon order was verified identical to every external paired
h5ad (md5 of the joined var_names `aecf2ca51e64daed`). No test2 and no external data
enters the fit.

**Baseline definitions.** Per (cell type, cytokine) mean profile minus the same cell
type's PBS mean gives a training delta tensor (18, 90, 666). From it:
`matched training lookup` = that delta; `cytokine mean` = mean over cell types
(cell-type agnostic); `cell-type mean` = mean over the 90 cytokines (cytokine
agnostic); `additive` = cytokine mean + cell-type mean - global mean; `no change` = zero.

**Metric conventions.** `sign_agree_topKpct` replicates
`experiments/cxp/cxp_sign_concordance.py` exactly: the top `max(4, round(K*666))`
features by DESCENDING |observed delta|, agreement `mean(np.sign(obs) == np.sign(pred))`.
`K = 1.00` is the all-feature column. Pearson and Spearman are over all 666 features.
`mae`/`rmse` were added because the no-change baseline is a constant zero vector, for
which sign agreement and correlation are structurally undefined.

**Aggregation convention - IMPORTANT.** Summary values are the **mean over cytokines
within a cell type, then the median over cell types**. This was verified against the
saved internal ALL90 table: it reproduces all-feature sign 0.6268, top-10% 0.7682,
Pearson 0.3547 and Spearman 0.3405 exactly, whereas a median-of-medians aggregation
gives 0.6254 / 0.7910 / 0.3375 / 0.3224. Any future table must use mean-then-median or
it will not be comparable to the published figures.

**Result.** The CxP transition model does not beat the simple baselines in its own
space. Internally it is behind the matched lookup, cytokine mean and additive on all
four metrics (all-feature sign 0.6268 vs 0.6871 / 0.6745 / 0.6729; Pearson 0.3547 vs
0.5683 / 0.5333 / 0.5326). Externally it leads no dataset outright: it ties the
cytokine mean on Kang all-feature sign (0.6592) and takes Kang top-10% (0.8657 vs
0.8358) and Kang Spearman (0.4752 vs 0.4722). The cytokine-agnostic cell-type mean is
the best method on both TNF datasets. Like-for-like across spaces, however, the same
cytokine-mean baseline gains +0.101 all-feature sign and +0.287 Spearman moving from
gene top-666 to pathway 666 - the evidence supports the representation, not the
transition model.


---

## 2026-12-03 - calibrated-metric evaluation (Miller et al. 2026), evaluation only

Adapted the Shift Bioscience calibration framework (doi 10.1038/s41587-026-03307-w, repo
MIT-licensed, vendored at commit 15361aec8392fb45a75c8c9da88ca5e6510fca97 under
scFMs/external/cellsimbench) to the UNSEEN-CONTEXT task, which their limitations section
leaves unaddressed. No file under src/state was touched.

New in experiments/cxp/figures/validation_2026_11/: cellsimbench_cxp/metrics.py (all six
primitives verified identical to the reference to 1e-12 by verify_metrics.py), build_de_layer.py,
build_controls.py, compute_drf.py, compute_drf_anchored.py, run_calibrated_benchmark.py,
make_forest.py, run_external_calibration.py, agg_drf.py; reports cellsimbench_audit.md,
cxp_task_mapping.md, calibration_report.md.

Findings: signal strength per condition is median 124/666 regulons vs 6/2000 genes. With a
CONTROL-ANCHORED negative control the two spaces calibrate equally on error and correlation
metrics (WMSE 0.62 vs 0.61) and differ only on sign metrics (all-feature 0.386 vs 0.015).
Recalibration does NOT change the model-versus-baseline ordering: CxP stays behind the
cytokine mean, additive and matched lookup on every calibrated metric. The technical-duplicate
positive control gives a within-context ceiling of 0.740 internally and 0.69-0.88 externally.

Two undocumented details of the reference implementation were replicated: R2 on deltas is
CLIPPED at -1.0, and the weighted-metric weights are SQUARED after min-max normalisation.
Two defects of ours are recorded in calibration_report.md sections D5 and D6: the first DRF
pass used an unanchored negative control (inflated DRF), and run_external_calibration.py
scores the model unanchored while the baselines are anchored, so external MSE/WMSE for the
model must not be quoted until fixed.


---

## 2026-12-07 - defects and conventions recorded retrospectively

These were found and fixed during the v012 evaluation campaign but never written up
here. Recorded now so the repository history explains the current pipeline.

**Control label fallback.** The v012 `pert_onehot_map.pt` contains no `control`
entry, only `PBS`. External datasets labelled `control` therefore silently failed to
map. The working chain relabels control -> PBS before `state tx infer` and back
afterwards; any new external dataset must do the same.

**`_concat_parts` cell loss.** The part-concatenation path dropped 352,960 cells,
concentrated in five cytokines rather than spread evenly, so the loss was invisible
in a total-count check. Fixed; verify per-cytokine counts after any rebuild.

**`state tx preprocess_infer` is a silent no-op.** The upstream subcommand returns
success without writing preprocessed output. Superseded by the wrapper
`experiments/cxp/cxp_tx_preprocess_infer.py`. Do not call the upstream command.

**GSE178429 encoded from an imputed panel.** The CxP encode had been reading a
2,000-gene imputed matrix, leaving 333 of 666 regulons structurally zero. Rebuilt
from `GSE178429_PBMCs_IFN_Control_1h6h_fullgene_v2.h5ad` (8,260 x 14,897 after the
GolgiPlug filter), giving 664/666 non-zero. Check regulon coverage on every new
external encode before using it.

**X_state embedding convention (settled empirically on Kang).** Use
`se600m_epoch4.ckpt` with the base `protein_embeddings.pt`, on
`normalize_total(1e4)` + `log1p` of each dataset's OWN full gene set. This
reproduces the stored legacy Kang embedding at per-cell cosine 0.996246 and
pseudobulk 0.999973, against a 0.998961 noise floor. Restricting the gene universe
to the training genes HURTS. Legacy minus corrected is +0.0053 Pearson, so no
existing gene-arm number required retraction. Provenance is written to
`.uns['x_state_provenance']`.

**Signed latent space.** The `[0, 14]` clip destroyed about 48% of the signed CxP
latent; evaluation must pass `--x-space signed` for the CxP arm. Do NOT pass it for
the X_state gene arm, whose `.X` holds expression and where the non-negativity is
real.
