# Parse X_state — STATE tx (arc-state 0.11.1)

All configs, inputs, Slurm helpers, logs, and training runs for **Parse cytokine atlas** with **`embed_key: X_state`** live here (not under `experiments/cxp/`).

## Current arm

**X_state + gene decoder**, all cytokines, donor holdout validation (same donor split as CollecTRI allcyto).

| Item | Path |
|------|------|
| Train config | `configs/train_X_state_gene_decoder_allcyto_donor_v011.yaml` |
| TOML | `tomls/nested_X_state_allcyto_donor.toml` |
| h5ad | `h5ad/allcyto_donor/` (+ `h5ad/x_state_train1.h5ad`, `test1_x_state.h5ad` for rebuild) |
| Checkpoints | `runs/run_X_state_gene_decoder_allcyto_donor_v011/` |

## Submit training chain

```bash
export STATE_ROOT=/iridisfs/ddnb/Luke/scFMs/cxp_state
cd "$STATE_ROOT"
source setup_uv_env.sh && uv sync

bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_allcyto_donor_scavenger_chain.sh
# CHAIN_ROUNDS=3 PARTITION=scavenger_l4  (defaults; 3 x 12h scavenger segments)

Append segments after the last job in a chain (same config, resumes `last.ckpt`):

```bash
bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_extend_chain.sh <JOB_ID> 2
```
```

Requires `h5ad/allcyto_donor/x_state_allcyto_{train2,test2}.h5ad`. Rebuild from train1/test1:

```bash
sbatch experiments/parse_x_state/scripts/build_allcyto_donor_h5ads.sh
```

Split definition: `/iridisfs/ddnb/Luke/cellxpathway/configs/v2/train2_test2.json`.
