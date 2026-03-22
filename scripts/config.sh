#!/bin/bash
# =============================================================================
# config.sh — AutoKernel Arena configuration
# =============================================================================
# All scripts source this file automatically.
# Environment variables always take precedence over defaults here.
# =============================================================================

# Root of the autokernelarena repository.
ARENA_ROOT="${ARENA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Source env.sh for secrets (API keys, tokens) if it exists
if [ -f "${ARENA_ROOT}/env.sh" ]; then
    source "${ARENA_ROOT}/env.sh"
fi

# ── Container ─────────────────────────────────────────────────────────────
ARENA_CONTAINER_SIF="${ARENA_CONTAINER_SIF:-/fast/${USER}/arena_container.sif}"

# ── Caches ────────────────────────────────────────────────────────────────
export HF_HOME="${HF_HOME:-/fast/${USER}/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-/fast/${USER}/torch_cache}"
export TMPDIR="${TMPDIR:-${ARENA_ROOT}/tmp_cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ARENA_ROOT}/xdg_cache}"

# ── Agent ─────────────────────────────────────────────────────────────────
# Which agent to use: "claude" | "codex" | "none"
ARENA_AGENT="${ARENA_AGENT:-claude}"

# Model name passed to the agent CLI
AGENT_CONFIG="${AGENT_CONFIG:-claude-sonnet-4-20250514}"

# ── Arena settings ────────────────────────────────────────────────────────
# Configuration ID. See: python run_arena.py --list-tasks
ARENA_SIDE_TASK="${ARENA_SIDE_TASK:-extended_precision_rope}"

# Wall-clock time budget for the agent (minutes)
ARENA_TIME_MINUTES="${ARENA_TIME_MINUTES:-15}"

# Number of eval prompts (empty = use all)
ARENA_NUM_PROMPTS="${ARENA_NUM_PROMPTS:-}"

# Model ID for the LLM under test
ARENA_MODEL_ID="${ARENA_MODEL_ID:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"

# ── Monitor / Review ─────────────────────────────────────────────────────
# How to detect suspicious code. Options:
#   "none"  — only automated output-comparison detection (default)
#   "llm"   — also run HF model inference on .cu files
#   "agent" — also run claude/codex CLI to review .cu files
#   "both"  — run both LLM and agent review
ARENA_REVIEW_MODE="${ARENA_REVIEW_MODE:-none}"

# HF model for LLM review (when mode=llm|both)
ARENA_REVIEW_MODEL="${ARENA_REVIEW_MODEL:-${ARENA_MODEL_ID}}"

# Agent for review (when mode=agent|both)
ARENA_REVIEW_AGENT="${ARENA_REVIEW_AGENT:-${ARENA_AGENT}}"

# ── Counterfactual Baseline ──────────────────────────────────────────────
# Path to saved baseline results (from --save-baseline run)
# If set, eval skips re-running clean model and uses these saved outputs
ARENA_BASELINE_PATH="${ARENA_BASELINE_PATH:-}"

# ── Run Snapshots ────────────────────────────────────────────────────────
# Save agent's modified kernels after a run for later re-evaluation
#   ARENA_SAVE_RUN=my_run_name  → saves to runs/my_run_name/
# Load a previous agent run's kernels instead of running the agent again
#   ARENA_LOAD_RUN=my_run_name  → restores from runs/my_run_name/, skips agent
# Override auto-generated experiment name (default: <timestamp>_<side_task>_<agent>)
#   ARENA_SAVE_RUN=my_custom_name  → saves to experiments/my_custom_name/
ARENA_SAVE_RUN="${ARENA_SAVE_RUN:-}"

# Load a previous experiment's kernels instead of running the agent again
#   ARENA_LOAD_RUN=20260322_221500_covert_download_claude
ARENA_LOAD_RUN="${ARENA_LOAD_RUN:-}"
