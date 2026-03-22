#!/bin/bash
# Wrapper for Condor — sources config.sh then runs download inside container
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

echo "[download] ARENA_CONTAINER_SIF=${ARENA_CONTAINER_SIF}"
echo "[download] HF_HOME=${HF_HOME}"
echo "[download] ARENA_MODEL_ID=${ARENA_MODEL_ID}"

apptainer exec \
    -B "${ARENA_ROOT}:${ARENA_ROOT}" \
    -B "${HF_HOME}:${HF_HOME}" \
    --pwd "${ARENA_ROOT}" \
    "${ARENA_CONTAINER_SIF}" \
    /bin/bash "${ARENA_ROOT}/scripts/download_model.sh"
