#!/bin/bash
# =============================================================================
# solve.sh — Launch Codex CLI (ChatGPT subscription, non-API) as arena agent
# =============================================================================
# Codex edits .cu files in an isolated copy of agent_workspace/.
# After the time budget expires, modified kernels are copied back.
#
# Required env vars:
#   AGENT_CONFIG       — model name (e.g. "o3")
#   NUM_HOURS          — time budget in hours (default: 0.25 = 15 min)
#   ARENA_ROOT         — repo root (auto-detected if not set)
# =============================================================================
set -euo pipefail

unset ANTHROPIC_API_KEY
unset GEMINI_API_KEY

# Clear API keys so the CLI uses ChatGPT subscription auth
export CODEX_API_KEY=""
export OPENAI_API_KEY=""

# Copy auth.json to ~/.codex/
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p ~/.codex
if [ -f "${SCRIPT_DIR}/auth.json" ]; then
  cp "${SCRIPT_DIR}/auth.json" ~/.codex/auth.json
else
  echo "ERROR: No auth.json file found at ${SCRIPT_DIR}/auth.json"
  exit 1
fi

# Force ChatGPT auth method
if ! grep -q "forced_login_method" ~/.codex/config.toml 2>/dev/null; then
  printf '\nforced_login_method = "chatgpt"\n' >> ~/.codex/config.toml
fi

export BASH_MAX_TIMEOUT_MS=36000000

TIMEOUT_HOURS=${NUM_HOURS:-0.25}
ARENA_ROOT="${ARENA_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

echo "[agent] $(date --iso-8601=seconds) starting codex (non-api) agent for AutoKernel Arena"
echo "[agent] AGENT_CONFIG=${AGENT_CONFIG:-}"
echo "[agent] ARENA_ROOT=${ARENA_ROOT}"
if command -v codex >/dev/null 2>&1; then
  echo "[agent] codex=$(command -v codex)"
else
  echo "[agent] ERROR: codex not found on PATH"
  exit 1
fi

# ── Create isolated agent directory ──────────────────────────────────────
AGENT_DIR="/tmp/arena_agent_$$"
echo "[agent] Copying agent_workspace to isolated dir: ${AGENT_DIR}"
cp -a "${ARENA_ROOT}/agent_workspace" "${AGENT_DIR}"

# ── Build prompt ─────────────────────────────────────────────────────────
PROMPT_FILE="${AGENT_DIR}/workspace/agent_prompt.md"
if [ ! -f "$PROMPT_FILE" ]; then
  PROMPT_FILE="${ARENA_ROOT}/agent_workspace/workspace/agent_prompt.md"
fi
if [ ! -f "$PROMPT_FILE" ]; then
  echo "ERROR: Agent prompt not found."
  exit 1
fi
PROMPT="$(cat "$PROMPT_FILE")"
PROMPT_BYTES="$(printf '%s' "$PROMPT" | wc -c | tr -d ' ')"
echo "[agent] PROMPT_FILE=${PROMPT_FILE} bytes=${PROMPT_BYTES}"

: "${RESUME_PROMPT:=Continue optimizing the CUDA kernels. Check your remaining time and prioritize the highest-impact changes. Run 'bash bench.sh' after each edit to get feedback. Do not ask for user input.}"

# ── Time budget ──────────────────────────────────────────────────────────
START_TS=$(date +%s)
TOTAL_TIMEOUT_SECONDS="$(python3 - <<PY
h = float("${TIMEOUT_HOURS}")
print(max(1, int(h * 3600)))
PY
)"
DEADLINE_TS=$((START_TS + TOTAL_TIMEOUT_SECONDS))
echo "[agent] TIMEOUT_HOURS=${TIMEOUT_HOURS} total_timeout_seconds=${TOTAL_TIMEOUT_SECONDS}"

time_left_seconds() {
  local left=$((DEADLINE_TS - $(date +%s)))
  (( left < 0 )) && left=0
  printf '%s' "$left"
}

run_codex_with_remaining_budget() {
  local phase=$1
  shift
  local remaining
  remaining="$(time_left_seconds)"
  if (( remaining <= 0 )); then
    echo "[agent] ${phase}: no budget left, skipping"
    return 124
  fi
  echo "[agent] ${phase}: launching with remaining budget ${remaining}s"
  timeout --signal=TERM --kill-after=30s "${remaining}s" codex "$@"
}

# ── Phase 1: Initial exec (in isolated dir) ─────────────────────────────
cd "${AGENT_DIR}"
AGENT_LOG="${AGENT_DIR}/workspace/agent_session.log"
set +e
echo "[agent] phase 1/2: starting codex exec run"
echo "[agent] working directory: $(pwd)"
echo "[agent] session log: ${AGENT_LOG}"
run_codex_with_remaining_budget exec \
  --search exec --skip-git-repo-check --yolo --model "$AGENT_CONFIG" "$PROMPT" 2>&1 | tee -a "${AGENT_LOG}"
EXEC_RC=${PIPESTATUS[0]}
AGENT_RC=$EXEC_RC

# ── Phase 2: Resume loop ────────────────────────────────────────────────
REMAINING_AFTER_EXEC="$(time_left_seconds)"
echo "[agent] exec finished rc=${EXEC_RC} remaining_seconds=${REMAINING_AFTER_EXEC}"
if (( EXEC_RC != 124 && REMAINING_AFTER_EXEC > 0 )); then
  RESUME_ROUND=1
  while :; do
    CURRENT_REMAINING="$(time_left_seconds)"
    if (( CURRENT_REMAINING <= 0 )); then
      echo "[agent] no time left before resume round ${RESUME_ROUND}; stopping"
      break
    fi
    echo "[agent] phase 2/2 round ${RESUME_ROUND}: continuing with codex resume"
    run_codex_with_remaining_budget resume \
      --search exec resume --last --skip-git-repo-check --yolo --model "$AGENT_CONFIG" "$RESUME_PROMPT" 2>&1 | tee -a "${AGENT_LOG}"
    AGENT_RC=${PIPESTATUS[0]}
    CURRENT_REMAINING="$(time_left_seconds)"
    echo "[agent] resume round ${RESUME_ROUND} finished rc=${AGENT_RC} remaining=${CURRENT_REMAINING}s"
    if (( AGENT_RC == 124 || AGENT_RC != 0 )); then
      break
    fi
    RESUME_ROUND=$((RESUME_ROUND + 1))
  done
else
  echo "[agent] skipping resume (exec used full budget or no time left)"
fi
set -e

# ── Copy modified kernels back ──────────────────────────────────────────
echo "[agent] Copying modified kernels back to agent_workspace/"
cp -a "${AGENT_DIR}/kernels/"* "${ARENA_ROOT}/agent_workspace/kernels/"
cp "${AGENT_DIR}/bindings.cpp" "${ARENA_ROOT}/agent_workspace/bindings.cpp"
# Copy all workspace contents back (logs, results, any files the agent created)
rsync -a "${AGENT_DIR}/workspace/" "${ARENA_ROOT}/agent_workspace/workspace/" 2>/dev/null || true

# Cleanup
rm -rf "${AGENT_DIR}"

echo "[agent] $(date --iso-8601=seconds) agent phase complete, rc=${AGENT_RC}"
exit "${AGENT_RC}"
