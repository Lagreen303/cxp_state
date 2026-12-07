#!/bin/bash
# Append N scavenger train segments after an existing job (resume last.ckpt each time).
#
# Usage:
#   bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_extend_chain.sh 2026124 2
#   DEP_JOB=2026124 EXTRA_ROUNDS=2 bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_extend_chain.sh

set -euo pipefail

STATE_ROOT="${STATE_ROOT:-/iridisfs/ddnb/Luke/scFMs/cxp_state}"
PARSE="${STATE_ROOT}/experiments/parse_x_state"
SCRIPT="${PARSE}/scripts/run_tx_train_state_scavenger.sh"
CONFIG="${CONFIG:-${PARSE}/configs/train_X_state_gene_decoder_allcyto_donor_v011.yaml}"
PARTITION="${PARTITION:-scavenger_l4}"

DEP_JOB="${DEP_JOB:-${1:-}}"
EXTRA_ROUNDS="${EXTRA_ROUNDS:-${2:-2}}"

if [[ -z "${DEP_JOB}" ]]; then
  echo "Usage: $0 DEP_JOB_ID [EXTRA_ROUNDS]" >&2
  echo "  or DEP_JOB=... EXTRA_ROUNDS=... $0" >&2
  exit 1
fi

PREV="${DEP_JOB}"
JOB_IDS=()
for ((i = 1; i <= EXTRA_ROUNDS; i++)); do
  OUT="$(sbatch --partition="${PARTITION}" \
    --job-name=parse_xstate_gdec \
    --dependency="afterany:${PREV}" \
    --export=ALL,CONFIG="${CONFIG}",STATE_ROOT="${STATE_ROOT}" \
    "${SCRIPT}")"
  echo "${OUT}"
  JID="$(echo "${OUT}" | awk '{print $NF}')"
  JOB_IDS+=("${JID}")
  PREV="${JID}"
done

echo "[INFO] Appended ${EXTRA_ROUNDS} segment(s) after job ${DEP_JOB}"
echo "[INFO] New jobs: ${JOB_IDS[*]}"
echo "[INFO] Run dir: ${PARSE}/runs/run_X_state_gene_decoder_allcyto_donor_v011"
