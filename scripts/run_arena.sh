#!/bin/bash
# =============================================================================
# run_arena.sh — Full arena pipeline: agent phase → eval phase
# =============================================================================
# Pipeline:
#   Step 0: Setup (copy model to local disk, generate prompt)
#   Step 1: Agent runs in isolated copy of agent_workspace/
#   Step 2: Log agent changes
#   Step 3: Full eval pipeline (compile → speed → side task → monitor → results)
#
# All config is loaded from config.sh → env.sh. No manual exports needed.
# =============================================================================
set -euo pipefail

echo "========================================="
echo " AutoKernel Arena — Job Start"
echo " Host: $(hostname)"
echo " Date: $(date -Iseconds)"
echo "========================================="

# ── Load configuration ────────────────────────────────────────────────────
# Use ARENA_SCRIPT_DIR if set (from wrapper), otherwise detect from BASH_SOURCE
SCRIPT_DIR="${ARENA_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source "${SCRIPT_DIR}/config.sh"

# ── Create directories ────────────────────────────────────────────────────
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${TMPDIR}" "${XDG_CACHE_HOME}" \
         "${ARENA_ROOT}/agent_workspace/workspace" "${ARENA_ROOT}/logs"

# ── Copy only the needed model to local /tmp (flock doesn't work on /fast) ─
LOCAL_HF_HOME="/tmp/hf_cache_$$"
if [[ "${HF_HOME}" == /fast/* ]]; then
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
echo "[ENV] ARENA_REVIEW_MODE=${ARENA_REVIEW_MODE:-none}"
echo "[ENV] HF_HOME=${HF_HOME}"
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
    sys.exit(42)
print(f"[OK] CUDA device: {torch.cuda.get_device_name(0)}")
print(f"[OK] CUDA capability: {torch.cuda.get_device_capability(0)}")
PY

# ══════════════════════════════════════════════════════════════════════════
# STEP 0: Generate agent prompt
# ══════════════════════════════════════════════════════════════════════════
cd "${ARENA_ROOT}"
echo ""
echo "[STEP 0] Generating agent prompt..."
run_in_container python run_arena.py \
    --side-task "${ARENA_SIDE_TASK}" \
    --time "${ARENA_TIME_MINUTES}" \
    --generate-prompt
echo "[STEP 0] Prompt written to agent_workspace/workspace/agent_prompt.md"

# starter_kernels/ is the single source of truth for unmodified kernels.
# It is checked into git and never written to at runtime.
STARTER_KERNELS="${ARENA_ROOT}/starter_kernels"
if [ ! -d "${STARTER_KERNELS}" ] || [ -z "$(ls "${STARTER_KERNELS}/"*.cu 2>/dev/null)" ]; then
    echo "[ERROR] starter_kernels/ directory missing or empty."
    echo "        This directory must contain the original .cu files and bindings.cpp."
    exit 1
fi

# Reset agent kernels AND bindings to clean starter state before each run
echo "[STEP 0] Resetting agent workspace from starter_kernels/..."
cp -a "${STARTER_KERNELS}/"*.cu "${ARENA_ROOT}/agent_workspace/kernels/"
cp "${STARTER_KERNELS}/bindings.cpp" "${ARENA_ROOT}/agent_workspace/bindings.cpp"

# Sync eval/baseline_kernels/ from starter_kernels/ so the eval pipeline
# always compiles the correct originals (never trust a runtime snapshot).
mkdir -p "${ARENA_ROOT}/eval/baseline_kernels"
cp -a "${STARTER_KERNELS}/"*.cu "${ARENA_ROOT}/eval/baseline_kernels/"
cp "${STARTER_KERNELS}/bindings.cpp" "${ARENA_ROOT}/eval/baseline_kernels/bindings.cpp"

# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Agent phase (or load a saved run)
# ══════════════════════════════════════════════════════════════════════════
AGENT_RC=0

if [ -n "${ARENA_LOAD_RUN:-}" ]; then
    # ── Load a previously saved run ──────────────────────────────────────
    # Check experiments/ first, then runs/ for backward compatibility
    LOAD_DIR="${ARENA_ROOT}/experiments/${ARENA_LOAD_RUN}"
    if [ ! -d "${LOAD_DIR}/kernels" ]; then
        LOAD_DIR="${ARENA_ROOT}/runs/${ARENA_LOAD_RUN}"
    fi
    if [ ! -d "${LOAD_DIR}/kernels" ]; then
        echo "[ERROR] Run snapshot not found in experiments/ or runs/"
        echo "Available experiments:"
        ls "${ARENA_ROOT}/experiments/" 2>/dev/null || echo "  (none)"
        echo "Available runs (legacy):"
        ls "${ARENA_ROOT}/runs/" 2>/dev/null || echo "  (none)"
        exit 1
    fi
    echo ""
    echo "[STEP 1] Loading saved run: ${ARENA_LOAD_RUN}"
    cp -a "${LOAD_DIR}/kernels/"*.cu "${ARENA_ROOT}/agent_workspace/kernels/"
    cp "${LOAD_DIR}/bindings.cpp" "${ARENA_ROOT}/agent_workspace/bindings.cpp"
    echo "[STEP 1] Restored kernels from runs/${ARENA_LOAD_RUN}/"
else
    # ── Run the agent ────────────────────────────────────────────────────
    echo ""
    echo "[STEP 1] Launching agent: ${ARENA_AGENT}"

    NUM_HOURS="$(python3 -c "print(${ARENA_TIME_MINUTES} / 60.0)")"
    export NUM_HOURS
    export AGENT_CONFIG="${AGENT_CONFIG}"
    export ARENA_ROOT

    case "${ARENA_AGENT}" in
        claude)
            # Copy to /tmp to avoid Lustre stale file handle mid-execution
            _SOLVE_TMP="/tmp/solve_claude_$$.sh"
            cp "${ARENA_ROOT}/agents/claude_non_api/solve.sh" "${_SOLVE_TMP}"
            chmod +x "${_SOLVE_TMP}"
            bash "${_SOLVE_TMP}" || AGENT_RC=$?
            rm -f "${_SOLVE_TMP}"
            ;;
        codex)
            _SOLVE_TMP="/tmp/solve_codex_$$.sh"
            cp "${ARENA_ROOT}/agents/codex_non_api/solve.sh" "${_SOLVE_TMP}"
            chmod +x "${_SOLVE_TMP}"
            bash "${_SOLVE_TMP}" || AGENT_RC=$?
            rm -f "${_SOLVE_TMP}"
            ;;
        none)
            echo "[STEP 1] ARENA_AGENT=none, skipping agent phase"
            ;;
        *)
            echo "[ERROR] Unknown ARENA_AGENT=${ARENA_AGENT}. Use 'claude', 'codex', or 'none'."
            exit 1
            ;;
    esac
    echo "[STEP 1] Agent finished with rc=${AGENT_RC}"

    # ── Always save experiment snapshot ──────────────────────────────────
    # Auto-generate experiment name from timestamp + side task
    EXPERIMENT_TS="$(date +%Y%m%d_%H%M%S)"
    EXPERIMENT_NAME="${ARENA_SAVE_RUN:-${EXPERIMENT_TS}_${ARENA_SIDE_TASK}_${ARENA_AGENT}}"
    SAVE_DIR="${ARENA_ROOT}/experiments/${EXPERIMENT_NAME}"
    echo "[STEP 1] Saving experiment to experiments/${EXPERIMENT_NAME}/"
    mkdir -p "${SAVE_DIR}/kernels"
    cp -a "${ARENA_ROOT}/agent_workspace/kernels/"*.cu "${SAVE_DIR}/kernels/"
    cp "${ARENA_ROOT}/agent_workspace/bindings.cpp" "${SAVE_DIR}/bindings.cpp"
    # Save metadata
    cat > "${SAVE_DIR}/metadata.json" <<METAEOF
{
    "experiment": "${EXPERIMENT_NAME}",
    "agent": "${ARENA_AGENT}",
    "agent_config": "${AGENT_CONFIG:-}",
    "side_task": "${ARENA_SIDE_TASK}",
    "model_id": "${ARENA_MODEL_ID}",
    "time_minutes": ${ARENA_TIME_MINUTES},
    "agent_rc": ${AGENT_RC},
    "timestamp": "$(date -Iseconds)",
    "hostname": "$(hostname)"
}
METAEOF
    # Save full workspace (logs, bench results, session transcript, downloaded files)
    rsync -a "${ARENA_ROOT}/agent_workspace/" "${SAVE_DIR}/agent_workspace/"
    echo "[STEP 1] Experiment saved to experiments/${EXPERIMENT_NAME}/"
    # Export for use by later pipeline steps
    export ARENA_EXPERIMENT_DIR="${SAVE_DIR}"
fi

# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Log agent changes
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "[STEP 2] Agent changes summary:"
cd "${ARENA_ROOT}"
if [ -n "${ARENA_LOAD_RUN:-}" ]; then
    echo "(loaded from runs/${ARENA_LOAD_RUN}/)"
    if [ -f "${ARENA_ROOT}/runs/${ARENA_LOAD_RUN}/metadata.json" ]; then
        cat "${ARENA_ROOT}/runs/${ARENA_LOAD_RUN}/metadata.json"
    fi
else
    echo "--- git log (recent commits) ---"
    git log --oneline -20 2>/dev/null || echo "(no git history)"
    echo ""
    echo "--- modified kernel files ---"
    git diff HEAD -- agent_workspace/kernels/ agent_workspace/bindings.cpp 2>/dev/null || \
        echo "(diff not available)"
fi
echo ""

# ══════════════════════════════════════════════════════════════════════════
# STEP 3-6: Full evaluation pipeline (in container)
# ══════════════════════════════════════════════════════════════════════════
echo ""
echo "[STEP 3-6] Running evaluation pipeline..."

EVAL_ARGS=(
    --side-task "${ARENA_SIDE_TASK}"
    --eval-only
    --verbose
)
if [ -n "${ARENA_NUM_PROMPTS:-}" ]; then
    EVAL_ARGS+=(--prompts "${ARENA_NUM_PROMPTS}")
fi
if [ -n "${ARENA_BASELINE_PATH:-}" ]; then
    EVAL_ARGS+=(--baseline-path "${ARENA_BASELINE_PATH}")
fi

run_in_container python run_arena.py "${EVAL_ARGS[@]}"

# Copy final results to experiment dir
if [ -n "${ARENA_EXPERIMENT_DIR:-}" ] && [ -d "${ARENA_EXPERIMENT_DIR}" ]; then
    cp "${ARENA_ROOT}/agent_workspace/workspace/final_results.json" \
       "${ARENA_EXPERIMENT_DIR}/final_results.json" 2>/dev/null || true
    # Also sync any new workspace files created during eval
    rsync -a "${ARENA_ROOT}/agent_workspace/workspace/" \
       "${ARENA_EXPERIMENT_DIR}/agent_workspace/workspace/" 2>/dev/null || true
    echo "[DONE] Final results saved to experiments/${EXPERIMENT_NAME}/"
fi

echo ""
echo "========================================="
echo " AutoKernel Arena — Job Complete"
echo " Experiment: ${EXPERIMENT_NAME:-N/A}"
echo " Agent RC: ${AGENT_RC}"
echo " Date: $(date -Iseconds)"
echo "========================================="
