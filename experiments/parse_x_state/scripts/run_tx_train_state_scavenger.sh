#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --mem=700G
#SBATCH --partition=scavenger_l4
#SBATCH --export=ALL
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --job-name=parse_xstate_gdec_scav
#SBATCH --output=/iridisfs/ddnb/Luke/scFMs/cxp_state/experiments/parse_x_state/logs/train-%x-%j.log

# STATE tx train (parse_x_state). Resumes from last.ckpt in the run dir when present.
#
# Usage:
#   CONFIG=experiments/parse_x_state/configs/train_X_state_gene_decoder_allcyto_donor_v011.yaml \
#     sbatch experiments/parse_x_state/scripts/run_tx_train_state_scavenger.sh

set -euo pipefail
STATE_ROOT="${STATE_ROOT:-/iridisfs/ddnb/Luke/scFMs/cxp_state}"
PARSE="${STATE_ROOT}/experiments/parse_x_state"
cd "$STATE_ROOT"
export SLURM_SUBMIT_DIR="$STATE_ROOT"
export UV_OFFLINE="${UV_OFFLINE:-1}"
DEFAULT="${PARSE}/configs/train_X_state_gene_decoder_allcyto_donor_v011.yaml"
CONFIG="${CONFIG:-$DEFAULT}"
if [[ ! -f "${CONFIG}" ]]; then
  CONFIG="${PARSE}/configs/$(basename "${CONFIG}")"
fi
if [[ ! -f "${CONFIG}" ]]; then
  echo "CONFIG not found: ${CONFIG}" >&2
  exit 1
fi
mkdir -p "${PARSE}/logs"
bash scripts/hpc/run_train_state.sh "$CONFIG"
