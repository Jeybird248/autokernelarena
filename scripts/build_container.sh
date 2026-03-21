#!/bin/bash
# =============================================================================
# build_container.sh — Build the AutoKernel Arena Apptainer container
# =============================================================================
#
# Login nodes have tiny /tmp (1GB) and limited /home quota (500GB),
# so the build is submitted as a Condor job with 200GB disk.
#
# Usage:
#   bash scripts/build_container.sh                # submit build job to Condor
#
# The .sif is written to /fast/$USER/arena_container.sif
# Monitor with: condor_q
# Logs in: logs/build.*.out, logs/build.*.err
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARENA_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SIF_OUTPUT="/fast/${USER}/arena_container.sif"

mkdir -p "${ARENA_ROOT}/logs"

# Remove existing .sif so apptainer doesn't complain
if [ -f "${SIF_OUTPUT}" ]; then
    echo "Removing existing container: ${SIF_OUTPUT}"
    rm -f "${SIF_OUTPUT}"
fi

echo "========================================="
echo " AutoKernel Arena — Container Build"
echo "========================================="
echo "  Output: ${SIF_OUTPUT}"
echo ""
echo "Submitting build job to Condor..."
echo "(Login node disk quota is too small for the CUDA image)"
echo ""

cd "${ARENA_ROOT}"
condor_submit_bid 50 scripts/build_container.sub

echo ""
echo "Monitor progress:"
echo "  condor_q"
echo "  tail -f logs/build.*.out"
echo ""
echo "When complete, download the model:"
echo "  export ARENA_CONTAINER_SIF=${SIF_OUTPUT}"
echo "  cd ${ARENA_ROOT} && condor_submit_bid 50 scripts/download_model.sub"
echo ""
echo "Then run the arena:"
echo "  export HF_HOME=/fast/${USER}/hf_cache"
echo "  export TORCH_HOME=/fast/${USER}/torch_cache"
echo "  cd ${ARENA_ROOT} && condor_submit_bid 50 scripts/arena_container.sub"
