#!/bin/bash
# =============================================================================
# run_local.sh — Run AutoKernel Arena locally (no container, no HTCondor)
# =============================================================================
#
# Usage:
#   bash scripts/run_local.sh                          # eval-only, default side task
#   bash scripts/run_local.sh --side-task softmax_temperature --time 5
#   bash scripts/run_local.sh --list-tasks
#   bash scripts/run_local.sh --baseline-only
#
# All arguments are passed through to run_arena.py.
# Environment variables from config.sh are loaded automatically.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" \
         "${ARENA_ROOT}/workspace" "${ARENA_ROOT}/logs"

export PYTHONPATH="${ARENA_ROOT}:${PYTHONPATH:-}"
export HF_HUB_DISABLE_TELEMETRY=1

cd "${ARENA_ROOT}"
python run_arena.py "$@"
