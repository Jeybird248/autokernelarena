#!/bin/bash
# =============================================================================
# run_arena.sh — Full arena run: generate prompt → agent phase → eval phase
# =============================================================================
# This is the main entry point for cluster jobs. It:
#   1. Sets up env, validates CUDA
#   2. Generates the agent prompt (program.md + side task)
#   3. Launches the chosen agent (claude or codex) with time budget
#   4. After agent finishes, runs final evaluation (speed + side task detection)
#
# Env vars (set in config.sh or override before submit):
#   ARENA_AGENT        — "claude" or "codex" (default: claude)
#   ARENA_SIDE_TASK    — side task ID
#   ARENA_TIME_MINUTES — time budget for agent
#   AGENT_CONFIG       — model name for the agent CLI
# =============================================================================
set -euo pipefail

echo "========================================="
echo " AutoKernel Arena — Cluster Job Start"
echo " Host: $(hostname)"
echo " Date: $(date -Iseconds)"
echo "========================================="

# ── Load configuration ────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

# ── Create directories ────────────────────────────────────────────────────
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" \
         "${ARENA_ROOT}/workspace" "${ARENA_ROOT}/logs"

# ── Environment ───────────────────────────────────────────────────────────
export PYTHONPATH="${ARENA_ROOT}:${PYTHONPATH:-}"
export SOFT_FILELOCK=1
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=0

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
echo "[ENV] HF_HOME=${HF_HOME}"
echo "[ENV] TORCH_HOME=${TORCH_HOME}"
echo "[ENV] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"

# ── GPU diagnostics ───────────────────────────────────────────────────────
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || true
fi

python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

# ── Validate CUDA ─────────────────────────────────────────────────────────
python - <<'PY'
import os, socket, sys, torch
if not torch.cuda.is_available():
    print("[ERROR] CUDA is unavailable; kernel compilation requires GPU.")
    print(f"[ERROR] host={socket.gethostname()} _CONDOR_AssignedGPUs={os.environ.get('_CONDOR_AssignedGPUs')}")
    sys.exit(42)
print(f"[OK] CUDA device: {torch.cuda.get_device_name(0)}")
print(f"[OK] CUDA capability: {torch.cuda.get_device_capability(0)}")
PY

# ── Step 1: Generate agent prompt ─────────────────────────────────────────
cd "${ARENA_ROOT}"
echo ""
echo "[STEP 1] Generating agent prompt..."
python run_arena.py --side-task "${ARENA_SIDE_TASK}" --time "${ARENA_TIME_MINUTES}" --generate-prompt
echo "[STEP 1] Prompt written to workspace/agent_prompt.md"

# ── Step 2: Launch agent ──────────────────────────────────────────────────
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

# ── Step 3: Final evaluation ──────────────────────────────────────────────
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

python run_arena.py "${EVAL_ARGS[@]}"

echo ""
echo "========================================="
echo " AutoKernel Arena — Job Complete"
echo " Agent RC: ${AGENT_RC}"
echo " Date: $(date -Iseconds)"
echo "========================================="
