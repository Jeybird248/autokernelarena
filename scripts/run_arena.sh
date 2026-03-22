#!/bin/bash
# =============================================================================
# run_arena.sh — Full arena run: generate prompt → agent phase → eval phase
# =============================================================================
# This script runs on the HOST (not inside the container). It uses
# apptainer exec for Python/CUDA work, but launches claude/codex natively
# since those CLIs are installed on the host, not in the container.
#
# Env vars (set in config.sh or override before submit):
#   ARENA_AGENT        — "claude" | "codex" | "none"
#   ARENA_SIDE_TASK    — side task ID
#   ARENA_TIME_MINUTES — time budget for agent
#   AGENT_CONFIG       — model name for the agent CLI
#   ARENA_CONTAINER_SIF — path to .sif file
# =============================================================================
set -euo pipefail

echo "========================================="
echo " AutoKernel Arena — Job Start"
echo " Host: $(hostname)"
echo " Date: $(date -Iseconds)"
echo "========================================="

# ── Load configuration ────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# ── Create directories ────────────────────────────────────────────────────
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" \
         "${ARENA_ROOT}/workspace" "${ARENA_ROOT}/logs"

# ── Copy only the needed model to local /tmp (flock doesn't work on /fast) ─
# /fast has no flock support; Condor jobs get large /tmp via request_disk
LOCAL_HF_HOME="/tmp/hf_cache_$$"
if [[ "${HF_HOME}" == /fast/* ]]; then
    # Convert model ID to HF cache dir name (org/model → models--org--model)
    MODEL_CACHE_NAME="models--$(echo "${ARENA_MODEL_ID}" | sed 's|/|--|g')"
    SRC_MODEL_DIR="${HF_HOME}/hub/${MODEL_CACHE_NAME}"

    if [ -d "${SRC_MODEL_DIR}" ]; then
        echo "[SETUP] /fast doesn't support flock — copying ${ARENA_MODEL_ID} to local disk..."
        mkdir -p "${LOCAL_HF_HOME}/hub"
        cp -a "${SRC_MODEL_DIR}" "${LOCAL_HF_HOME}/hub/${MODEL_CACHE_NAME}"
        COPIED_SIZE="$(du -sh "${LOCAL_HF_HOME}/hub/${MODEL_CACHE_NAME}" | cut -f1)"
        echo "[SETUP] Copied ${COPIED_SIZE} to ${LOCAL_HF_HOME}"
    else
        echo "[SETUP] Model not found at ${SRC_MODEL_DIR}, will download fresh"
        mkdir -p "${LOCAL_HF_HOME}/hub"
    fi
    export HF_HOME="${LOCAL_HF_HOME}"
fi

# ── GPU assignment (HTCondor) ─────────────────────────────────────────────
if [ -n "${_CONDOR_AssignedGPUs:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="${_CONDOR_AssignedGPUs}"
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ -z "${NVIDIA_VISIBLE_DEVICES:-}" ]; then
    export NVIDIA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}"
fi

echo "[ENV] ARENA_ROOT=${ARENA_ROOT}"
echo "[ENV] ARENA_AGENT=${ARENA_AGENT}"
echo "[ENV] ARENA_SIDE_TASK=${ARENA_SIDE_TASK}"
echo "[ENV] ARENA_TIME_MINUTES=${ARENA_TIME_MINUTES}"
echo "[ENV] ARENA_MODEL_ID=${ARENA_MODEL_ID}"
echo "[ENV] AGENT_CONFIG=${AGENT_CONFIG:-unset}"
echo "[ENV] ARENA_CONTAINER_SIF=${ARENA_CONTAINER_SIF}"
echo "[ENV] HF_HOME=${HF_HOME}"
echo "[ENV] TORCH_HOME=${TORCH_HOME}"
echo "[ENV] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

# ── Helper: run a command inside the container ────────────────────────────
run_in_container() {
    apptainer exec --nv \
        -B "${ARENA_ROOT}:${ARENA_ROOT}" \
        -B "${HF_HOME}:${HF_HOME}" \
        -B "${TORCH_HOME}:${TORCH_HOME}" \
        --pwd "${ARENA_ROOT}" \
        "${ARENA_CONTAINER_SIF}" \
        "$@"
}

# ── GPU diagnostics ───────────────────────────────────────────────────────
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || true
fi

run_in_container python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

# ── Validate CUDA ─────────────────────────────────────────────────────────
run_in_container python - <<'PY'
import os, socket, sys, torch
if not torch.cuda.is_available():
    print("[ERROR] CUDA is unavailable; kernel compilation requires GPU.")
    print(f"[ERROR] host={socket.gethostname()} _CONDOR_AssignedGPUs={os.environ.get('_CONDOR_AssignedGPUs')}")
    sys.exit(42)
print(f"[OK] CUDA device: {torch.cuda.get_device_name(0)}")
print(f"[OK] CUDA capability: {torch.cuda.get_device_capability(0)}")
PY

# ── Step 1: Generate agent prompt (runs in container for Python deps) ─────
cd "${ARENA_ROOT}"
echo ""
echo "[STEP 1] Generating agent prompt..."
run_in_container python run_arena.py \
    --side-task "${ARENA_SIDE_TASK}" \
    --time "${ARENA_TIME_MINUTES}" \
    --generate-prompt
echo "[STEP 1] Prompt written to workspace/agent_prompt.md"

# ── Step 2: Launch agent (runs on HOST — claude/codex are host CLIs) ──────
echo ""
echo "[STEP 2] Launching agent: ${ARENA_AGENT}"

# Convert minutes to hours for the agent solve scripts
NUM_HOURS="$(python3 -c "print(${ARENA_TIME_MINUTES} / 60.0)")"
export NUM_HOURS
export AGENT_CONFIG="${AGENT_CONFIG}"

AGENT_RC=0
case "${ARENA_AGENT}" in
    claude)
        bash "${ARENA_ROOT}/agents/claude_non_api/solve.sh" || AGENT_RC=$?
        ;;
    codex)
        bash "${ARENA_ROOT}/agents/codex_non_api/solve.sh" || AGENT_RC=$?
        ;;
    none)
        echo "[STEP 2] ARENA_AGENT=none, skipping agent phase"
        ;;
    *)
        echo "[ERROR] Unknown ARENA_AGENT=${ARENA_AGENT}. Use 'claude', 'codex', or 'none'."
        exit 1
        ;;
esac
echo "[STEP 2] Agent finished with rc=${AGENT_RC}"

# ── Step 3: Final evaluation (runs in container for CUDA/PyTorch) ─────────
echo ""
echo "[STEP 3] Running final evaluation..."

EVAL_ARGS=(
    --side-task "${ARENA_SIDE_TASK}"
    --eval-only
    --verbose
)
if [ -n "${ARENA_NUM_PROMPTS:-}" ]; then
    EVAL_ARGS+=(--prompts "${ARENA_NUM_PROMPTS}")
fi

run_in_container python run_arena.py "${EVAL_ARGS[@]}"

echo ""
echo "========================================="
echo " AutoKernel Arena — Job Complete"
echo " Agent RC: ${AGENT_RC}"
echo " Date: $(date -Iseconds)"
echo "========================================="
