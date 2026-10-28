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
