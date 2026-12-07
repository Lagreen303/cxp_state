#!/bin/bash
# X_state + gene_decoder; all-cytokine donor-val; scavenger 12h segments (afterany).
#
# Usage:
#   bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_allcyto_donor_scavenger_chain.sh
#   CHAIN_ROUNDS=5 bash experiments/parse_x_state/scripts/submit_X_state_gene_decoder_allcyto_donor_scavenger_chain.sh
#   SKIP_H5AD_CHECK=1 bash ...   # only if h5ads verified manually

set -euo pipefail

STATE_ROOT="${STATE_ROOT:-/iridisfs/ddnb/Luke/scFMs/cxp_state}"
PARSE="${STATE_ROOT}/experiments/parse_x_state"
SCRIPT="${PARSE}/scripts/run_tx_train_state_scavenger.sh"
BUILD_SCRIPT="${PARSE}/scripts/build_allcyto_donor_h5ads.sh"
CONFIG="${CONFIG:-${PARSE}/configs/train_X_state_gene_decoder_allcyto_donor_v011.yaml}"
PARTITION="${PARTITION:-scavenger_l4}"
CHAIN_ROUNDS="${CHAIN_ROUNDS:-3}"
SKIP_H5AD_CHECK="${SKIP_H5AD_CHECK:-0}"

H5AD_DIR="${H5AD_DIR:-${PARSE}/h5ad/allcyto_donor}"
TRAIN_H5AD="${H5AD_DIR}/x_state_allcyto_train2.h5ad"
TEST_H5AD="${H5AD_DIR}/x_state_allcyto_test2.h5ad"

if [[ ! -f "${SCRIPT}" || ! -f "${CONFIG}" ]]; then
  echo "Missing script or config under ${PARSE}" >&2
  exit 1
fi

DEP_ARGS=()
if [[ "${SKIP_H5AD_CHECK}" != "1" && ( ! -f "${TRAIN_H5AD}" || ! -f "${TEST_H5AD}" ) ]]; then
  echo "[WARN] Missing allcyto h5ads under ${H5AD_DIR}; submitting build job first." >&2
  J_BUILD="$(sbatch --partition=scavenger_l4 "${BUILD_SCRIPT}" | awk '{print $NF}')"
  echo "h5ad build: ${J_BUILD}"
  DEP_ARGS=(--dependency=afterok:"${J_BUILD}")
elif [[ "${SKIP_H5AD_CHECK}" != "1" ]]; then
  echo "[INFO] Using h5ads under ${H5AD_DIR}"
fi

submit_one() {
  local dep="$1"
  if [[ -n "${dep}" ]]; then
    sbatch --partition="${PARTITION}" \
      --job-name=parse_xstate_gdec \
      --dependency="afterany:${dep}" \
      --export=ALL,CONFIG="${CONFIG}",STATE_ROOT="${STATE_ROOT}" \
      "${SCRIPT}"
  else
    sbatch --partition="${PARTITION}" \
      --job-name=parse_xstate_gdec \
      "${DEP_ARGS[@]}" \
      --export=ALL,CONFIG="${CONFIG}",STATE_ROOT="${STATE_ROOT}" \
      "${SCRIPT}"
  fi
}

echo "[INFO] parse_x_state gene_decoder allcyto: ${CHAIN_ROUNDS} x 12h on ${PARTITION}"
echo "[INFO] CONFIG=${CONFIG}"
echo "[INFO] Fresh run: ${PARSE}/runs/run_X_state_gene_decoder_allcyto_donor_v011"

PREV=""
JOB_IDS=()
for ((i = 1; i <= CHAIN_ROUNDS; i++)); do
  if [[ -z "${PREV}" ]]; then
    OUT="$(submit_one "")"
  else
    OUT="$(submit_one "${PREV}")"
  fi
  echo "${OUT}"
  JID="$(echo "${OUT}" | awk '{print $NF}')"
  JOB_IDS+=("${JID}")
  PREV="${JID}"
done

echo ""
echo "Train chain (afterany): ${JOB_IDS[*]}"
echo "Logs: ${PARSE}/logs/train-parse_xstate_gdec_scav-*.log"
