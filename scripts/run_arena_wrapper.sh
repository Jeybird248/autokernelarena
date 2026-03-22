#!/bin/bash
# Wrapper to avoid lustre stale file handle on long-running scripts.
# Copies run_arena.sh to /tmp and executes from there, but preserves
# the original SCRIPT_DIR so config.sh can be found.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SCRIPT="/tmp/run_arena_$$.sh"

cp "${SCRIPT_DIR}/run_arena.sh" "${LOCAL_SCRIPT}"
chmod +x "${LOCAL_SCRIPT}"

# Export the real scripts directory so run_arena.sh finds config.sh
export ARENA_SCRIPT_DIR="${SCRIPT_DIR}"

exec bash "${LOCAL_SCRIPT}" "$@"
