#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=08:00:00
#SBATCH --mem=600G
#SBATCH --partition=scavenger_l4
#SBATCH --cpus-per-task=8
#SBATCH --job-name=parse_xstate_allcyto_h5ad
#SBATCH --output=/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/parse_x_state/logs/build-allcyto-donor-%j.log

set -euo pipefail
STATE_ROOT="${STATE_ROOT:-/iridisfs/ddnb/Luke/scFMs/cxp_state}"
PARSE="${STATE_ROOT}/experiments/parse_x_state"
cd "$STATE_ROOT"
mkdir -p "${PARSE}/logs" "${PARSE}/h5ad/allcyto_donor"
export UV_OFFLINE="${UV_OFFLINE:-1}"
uv run python experiments/cxp/build_allcyto_donor_h5ads.py \
  --train1 "${PARSE}/h5ad/x_state_train1.h5ad" \
  --test1 "${PARSE}/h5ad/test1_x_state.h5ad" \
  --out-dir "${PARSE}/h5ad/allcyto_donor" \
  --embed-key X_state \
  --train2-name x_state_allcyto_train2.h5ad \
  --test2-name x_state_allcyto_test2.h5ad
