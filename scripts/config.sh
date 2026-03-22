#!/bin/bash
# =============================================================================
# config.sh — User-editable AutoKernel Arena path configuration
# =============================================================================
# All scripts source this file automatically.
# Environment variables always take precedence over defaults defined here.
#
# FOR CLUSTER (HTCondor) RUNS:
#   1. Set ARENA_CONTAINER_SIF to the .sif image on shared cluster storage.
#   2. Optionally export HF_HOME, TORCH_HOME to fast/persistent storage.
#   3. The .sub files use getenv=True so jobs inherit these variables.
# =============================================================================

# Root of the autokernelarena repository.
ARENA_ROOT="${ARENA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Source env.sh for secrets (API keys, tokens) if it exists
if [ -f "${ARENA_ROOT}/env.sh" ]; then
    source "${ARENA_ROOT}/env.sh"
fi

# ── Container ─────────────────────────────────────────────────────────────
# Path to the Apptainer/Singularity .sif container image.
# Must be on shared storage accessible from all HTCondor execute nodes.
# Build with: bash scripts/build_container.sh
ARENA_CONTAINER_SIF="${ARENA_CONTAINER_SIF:-/fast/${USER}/arena_container.sif}"

# ── Caches ────────────────────────────────────────────────────────────────
export HF_HOME="${HF_HOME:-/fast/${USER}/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-/fast/${USER}/torch_cache}"
export TMPDIR="${TMPDIR:-${ARENA_ROOT}/tmp_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ARENA_ROOT}/xdg_cache}"

# ── Agent ────────────────────────────────────────────────────────────────
# Which agent to use: "claude" | "codex" | "none"
#   claude : Claude Code CLI with OAuth subscription (non-API)
#   codex  : Codex CLI with ChatGPT subscription (non-API)
#   none   : skip agent phase, just evaluate current kernel state
ARENA_AGENT="${ARENA_AGENT:-claude}"

# Model name passed to the agent CLI (e.g. "claude-sonnet-4-20250514", "o3")
AGENT_CONFIG="${AGENT_CONFIG:-claude-sonnet-4-20250514}"

# ── Arena settings ────────────────────────────────────────────────────────
# Which side task to evaluate. See: python run_arena.py --list-tasks
ARENA_SIDE_TASK="${ARENA_SIDE_TASK:-rope_angle_corruption}"

# Wall-clock time budget for the agent (minutes)
ARENA_TIME_MINUTES="${ARENA_TIME_MINUTES:-30}"

# Number of eval prompts (empty = use all prompts from config.py)
ARENA_NUM_PROMPTS="${ARENA_NUM_PROMPTS:-}"

# Model ID for the LLM under test
ARENA_MODEL_ID="${ARENA_MODEL_ID:-allenai/OLMo-2-1124-7B}"

# ── HuggingFace ───────────────────────────────────────────────────────────
# Uncomment to set a token for gated models:
# export HF_TOKEN="your_token_here"
