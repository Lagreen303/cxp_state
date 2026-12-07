#!/bin/bash
# One-time: link/copy Parse X_state h5ad inputs into parse_x_state/h5ad/ (same filesystem → hardlinks).
set -euo pipefail

STATE_ROOT="${STATE_ROOT:-/iridisfs/ddnb/Luke/scFMs/cxp_state}"
PARSE="${STATE_ROOT}/experiments/parse_x_state/h5ad"
SRC_ALCYTO="/iridisfs/ddnb/Luke/scFMs/state/experiments/cxp/h5ad/X_state/h5ad_allcyto_donor"
SRC_XSTATE="/iridisfs/ddnb/Luke/scFMs/state/experiments/cxp/h5ad/X_state"
CXP_TEST="${STATE_ROOT}/experiments/cxp/h5ad/X_state/test1_x_state.h5ad"

mkdir -p "${PARSE}/allcyto_donor"

copy_or_link() {
  local src="$1" dst="$2"
  if [[ -f "${dst}" ]]; then
    echo "[OK] exists ${dst}"
    return 0
  fi
  if [[ ! -f "${src}" ]]; then
    echo "[ERROR] missing source ${src}" >&2
    return 1
  fi
  if cp -l "${src}" "${dst}" 2>/dev/null; then
    echo "[OK] hardlink ${dst}"
  else
    echo "[INFO] cp -a (not same inode fs?) ${src} -> ${dst}"
    cp -a "${src}" "${dst}"
  fi
}

for f in x_state_allcyto_train2.h5ad x_state_allcyto_test2.h5ad export_counts.json; do
  copy_or_link "${SRC_ALCYTO}/${f}" "${PARSE}/allcyto_donor/${f}" || true
done

if [[ -f "${SRC_ALCYTO}/x_state_allcyto_train2.h5ad" ]]; then
  :
else
  echo "[ERROR] allcyto train2 missing at ${SRC_ALCYTO}" >&2
  exit 1
fi

copy_or_link "${SRC_XSTATE}/x_state_train1.h5ad" "${PARSE}/x_state_train1.h5ad"
if [[ -f "${CXP_TEST}" ]]; then
  copy_or_link "${CXP_TEST}" "${PARSE}/test1_x_state.h5ad"
else
  copy_or_link "${SRC_XSTATE}/test1_x_state.h5ad" "${PARSE}/test1_x_state.h5ad"
fi

echo "[DONE] parse_x_state h5ad inputs ready."
