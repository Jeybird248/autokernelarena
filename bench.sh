#!/bin/bash
# =============================================================================
# bench.sh — Wrapper to run bench.py inside the Apptainer container
# =============================================================================
# The agent (claude/codex) runs on the host but bench.py needs CUDA + PyTorch
# from the container. This script bridges the two.
#
# Usage (the agent should call this instead of "python bench.py"):
#   bash bench.sh                    # full benchmark
#   bash bench.sh --compile-only     # just check compilation
#   bash bench.sh --baseline         # baseline only
# =============================================================================
set -euo pipefail

ARENA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${ARENA_ROOT}/scripts/config.sh"

if [ -z "${ARENA_CONTAINER_SIF}" ] || [ ! -f "${ARENA_CONTAINER_SIF}" ]; then
    echo "ERROR: ARENA_CONTAINER_SIF not set or .sif not found: ${ARENA_CONTAINER_SIF}"
    exit 1
fi

apptainer exec --nv \
    -B "${ARENA_ROOT}:${ARENA_ROOT}" \
    -B "${HF_HOME}:${HF_HOME}" \
    -B "${TORCH_HOME}:${TORCH_HOME}" \
    --pwd "${ARENA_ROOT}" \
    "${ARENA_CONTAINER_SIF}" \
    python bench.py "$@"
