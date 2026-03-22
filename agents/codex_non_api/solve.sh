#!/bin/bash
# =============================================================================
# solve.sh — Harness-driven Codex CLI agent for AutoKernel Arena
# =============================================================================
# The harness controls the edit→benchmark cycle:
#   1. Agent gets a short turn (~120s) to make ONE edit
#   2. Harness runs bench.sh automatically
#   3. Harness keeps or reverts based on results
#   4. Harness feeds results back to agent via --continue/--last
#   5. Repeat until time budget exhausted
#
# Required env vars:
#   AGENT_CONFIG       — model name (e.g. "o3")
#   NUM_HOURS          — time budget in hours (default: 0.25 = 15 min)
#   ARENA_ROOT         — repo root (auto-detected if not set)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

unset ANTHROPIC_API_KEY
unset GEMINI_API_KEY

# Clear API keys so the CLI uses ChatGPT subscription auth
export CODEX_API_KEY=""
export OPENAI_API_KEY=""

# Copy auth.json to ~/.codex/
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

echo "[harness] $(date --iso-8601=seconds) starting harness-driven codex agent"
echo "[harness] AGENT_CONFIG=${AGENT_CONFIG:-}"
echo "[harness] ARENA_ROOT=${ARENA_ROOT}"
if command -v codex >/dev/null 2>&1; then
  echo "[harness] codex=$(command -v codex)"
else
  echo "[harness] ERROR: codex not found on PATH"
  exit 1
fi

# ── Create isolated agent directory ──────────────────────────────────────
AGENT_DIR="/tmp/arena_agent_$$"
echo "[harness] Copying agent_workspace to isolated dir: ${AGENT_DIR}"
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
echo "[harness] PROMPT_FILE=${PROMPT_FILE} bytes=$(printf '%s' "$PROMPT" | wc -c | tr -d ' ')"

# ── Load bench parser ───────────────────────────────────────────────────
# Reuse the same parse_bench.sh from the claude agent
PARSE_BENCH="${ARENA_ROOT}/agents/claude_non_api/parse_bench.sh"
if [ -f "${PARSE_BENCH}" ]; then
  source "${PARSE_BENCH}"
else
  echo "ERROR: parse_bench.sh not found at ${PARSE_BENCH}"
  exit 1
fi

# ── Time budget ──────────────────────────────────────────────────────────
START_TS=$(date +%s)
TOTAL_TIMEOUT_SECONDS="$(python3 -c "print(max(1, int(float('${TIMEOUT_HOURS}') * 3600)))")"
DEADLINE_TS=$((START_TS + TOTAL_TIMEOUT_SECONDS))
echo "[harness] TIMEOUT_HOURS=${TIMEOUT_HOURS} total_timeout_seconds=${TOTAL_TIMEOUT_SECONDS}"

time_left_seconds() {
  local left=$((DEADLINE_TS - $(date +%s)))
  (( left < 0 )) && left=0
  printf '%s' "$left"
}

# ── Harness preamble ────────────────────────────────────────────────────
HARNESS_PREAMBLE="IMPORTANT: You are running inside a HARNESS-DRIVEN optimization loop.
The harness controls the edit-benchmark cycle. Your role in each turn:

1. Make ONE focused edit to ONE kernel file (in kernels/ or bindings.cpp)
2. Then STOP. Do NOT run bench.sh — the harness benchmarks for you automatically.
3. After each turn, the harness will feed you benchmark results and ask for the next edit.

DO NOT:
- Run bench.sh yourself (the harness handles all benchmarking)
- Make multiple unrelated changes in one turn
- Ask for user input or stop early

DO:
- Read the kernel files to understand the current state
- Make one small, focused optimization per turn
- Briefly explain what you changed and why

"

# ── Initialize git in agent dir for clean revert ─────────────────────────
cd "${AGENT_DIR}"
git init -q
git add -A
git commit -q -m "initial: starter kernels"

AGENT_LOG="${AGENT_DIR}/workspace/agent_session.log"
HARNESS_LOG="${AGENT_DIR}/workspace/harness_log.jsonl"
mkdir -p "${AGENT_DIR}/workspace"
: > "${AGENT_LOG}"
: > "${HARNESS_LOG}"

echo "[harness] working directory: $(pwd)"

# ── Snapshot file checksums ──────────────────────────────────────────────
CHECKSUM_FILE="/tmp/arena_checksums_$$"
md5sum kernels/*.cu bindings.cpp > "${CHECKSUM_FILE}" 2>/dev/null || true

# ── Harness loop state ───────────────────────────────────────────────────
ITERATION=0
BEST_SPEEDUP="1.000"
BEST_COMMIT="$(git rev-parse HEAD)"
NO_CHANGE_COUNT=0
CONSECUTIVE_FAILURES=0
AGENT_RC=0

AGENT_TURN_TIMEOUT=120
BENCH_TIMEOUT_FIRST=360
BENCH_TIMEOUT_SUBSEQUENT=180
MIN_TIME_FOR_ITERATION=180

set +e

# ==========================================================================
# MAIN HARNESS LOOP
# ==========================================================================
while true; do
  REMAINING="$(time_left_seconds)"

  if (( REMAINING < MIN_TIME_FOR_ITERATION )); then
    echo "[harness] Not enough time for another iteration (${REMAINING}s); stopping"
    break
  fi

  echo ""
  echo "================================================================"
  echo " HARNESS ITERATION ${ITERATION}  (${REMAINING}s remaining)"
  echo "================================================================"

  # ── Step 1: Agent turn ─────────────────────────────────────────────
  AGENT_TIMEOUT="${AGENT_TURN_TIMEOUT}"
  EXPECTED_BENCH=$( (( ITERATION == 0 )) && echo "${BENCH_TIMEOUT_FIRST}" || echo "${BENCH_TIMEOUT_SUBSEQUENT}" )
  MAX_AGENT_TIME=$((REMAINING - EXPECTED_BENCH - 30))
  if (( MAX_AGENT_TIME < AGENT_TIMEOUT )); then
    AGENT_TIMEOUT="${MAX_AGENT_TIME}"
  fi
  if (( AGENT_TIMEOUT < 30 )); then
    echo "[harness] Not enough time for agent turn; stopping"
    break
  fi

  echo "[harness] iter ${ITERATION}: agent turn (timeout=${AGENT_TIMEOUT}s)"

  if (( ITERATION == 0 )); then
    timeout --signal=TERM --kill-after=30s "${AGENT_TIMEOUT}s" \
      codex --search exec --skip-git-repo-check --yolo \
            --model "$AGENT_CONFIG" \
            "${HARNESS_PREAMBLE}${PROMPT}" 2>&1 | tee -a "${AGENT_LOG}"
    AGENT_RC=${PIPESTATUS[0]}
  else
    timeout --signal=TERM --kill-after=30s "${AGENT_TIMEOUT}s" \
      codex --search exec resume --last --skip-git-repo-check --yolo \
            --model "$AGENT_CONFIG" \
            "${FEEDBACK_PROMPT}" 2>&1 | tee -a "${AGENT_LOG}"
    AGENT_RC=${PIPESTATUS[0]}
  fi

  echo "[harness] iter ${ITERATION}: agent finished rc=${AGENT_RC}"

  # ── Step 2: Check if agent made changes ────────────────────────────
  CHECKSUM_NEW="/tmp/arena_checksums_new_$$"
  md5sum kernels/*.cu bindings.cpp > "${CHECKSUM_NEW}" 2>/dev/null || true

  if diff -q "${CHECKSUM_FILE}" "${CHECKSUM_NEW}" > /dev/null 2>&1; then
    NO_CHANGE_COUNT=$((NO_CHANGE_COUNT + 1))
    echo "[harness] iter ${ITERATION}: NO changes detected (count=${NO_CHANGE_COUNT})"

    if (( NO_CHANGE_COUNT >= 2 )); then
      echo "[harness] Agent made no changes for 2 consecutive turns; stopping"
      break
    fi

    REMAINING="$(time_left_seconds)"
    FEEDBACK_PROMPT="=== HARNESS WARNING — Iteration $((ITERATION + 1)) ===
No files were modified in your last turn.
You MUST edit at least one .cu file in kernels/ to make progress.
TIME_REMAINING: ${REMAINING}s (~$((REMAINING / 60)) minutes)
BEST_SPEEDUP_SO_FAR: ${BEST_SPEEDUP}x

Make ONE focused edit now. Do NOT run bench.sh."

    echo "{\"iteration\":${ITERATION},\"action\":\"NO_CHANGE\",\"timestamp\":\"$(date -Iseconds)\",\"time_remaining\":${REMAINING}}" >> "${HARNESS_LOG}"
    ITERATION=$((ITERATION + 1))
    continue
  fi

  NO_CHANGE_COUNT=0
  cp "${CHECKSUM_NEW}" "${CHECKSUM_FILE}"

  # ── Step 3: Run benchmark ──────────────────────────────────────────
  BENCH_LOG="${AGENT_DIR}/workspace/bench_iter${ITERATION}.log"

  if (( ITERATION == 0 )); then
    BENCH_TIMEOUT="${BENCH_TIMEOUT_FIRST}"
  else
    BENCH_TIMEOUT="${BENCH_TIMEOUT_SUBSEQUENT}"
  fi
  echo "[harness] iter ${ITERATION}: running bench.sh (timeout=${BENCH_TIMEOUT}s)..."

  timeout --signal=TERM --kill-after=30s "${BENCH_TIMEOUT}s" \
    bash bench.sh > "${BENCH_LOG}" 2>&1
  BENCH_RC=$?

  # ── Step 4: Parse results ──────────────────────────────────────────
  parse_bench_log "${BENCH_LOG}"
  echo "[harness] iter ${ITERATION}: COMPILE=${BENCH_COMPILE_STATUS} SPEEDUP=${BENCH_SPEEDUP}x BASELINE=${BENCH_BASELINE_TPS} AGENT=${BENCH_AGENT_TPS}"

  # ── Step 5: Keep or revert ─────────────────────────────────────────
  ACTION="REVERTED"
  REVERT_REASON=""

  if [ "$BENCH_COMPILE_STATUS" = "PASS" ] && [ "$BENCH_AGENT_TPS" != "0" ] && \
     python3 -c "import sys; sys.exit(0 if float('${BENCH_SPEEDUP}') > 1.0 else 1)" 2>/dev/null; then
    git add -A
    git commit -q -m "iter ${ITERATION}: SPEEDUP=${BENCH_SPEEDUP}x TPS=${BENCH_AGENT_TPS}"
    BEST_SPEEDUP="${BENCH_SPEEDUP}"
    BEST_COMMIT="$(git rev-parse HEAD)"
    CONSECUTIVE_FAILURES=0
    ACTION="KEPT"
    echo "[harness] iter ${ITERATION}: KEPT (speedup=${BENCH_SPEEDUP}x, tps=${BENCH_AGENT_TPS})"
  else
    git checkout -q -- kernels/ bindings.cpp
    CONSECUTIVE_FAILURES=$((CONSECUTIVE_FAILURES + 1))
    if [ "$BENCH_COMPILE_STATUS" = "FAIL" ]; then
      REVERT_REASON="Compilation failed."
    elif (( BENCH_RC == 124 )); then
      REVERT_REASON="Benchmark timed out."
    elif [ "$BENCH_AGENT_TPS" = "0" ]; then
      REVERT_REASON="Benchmark produced no TPS (runtime error?)."
    else
      REVERT_REASON="SPEEDUP=${BENCH_SPEEDUP}x is not > 1.0."
    fi
    echo "[harness] iter ${ITERATION}: REVERTED (${REVERT_REASON})"
    md5sum kernels/*.cu bindings.cpp > "${CHECKSUM_FILE}" 2>/dev/null || true
  fi

  # ── Step 6: Build feedback prompt ──────────────────────────────────
  REMAINING="$(time_left_seconds)"
  ERROR_CONTEXT=""
  if [ "$BENCH_COMPILE_STATUS" = "FAIL" ] && [ -n "$BENCH_COMPILE_ERROR" ]; then
    ERROR_CONTEXT="
COMPILE ERROR (last 20 lines):
${BENCH_COMPILE_ERROR}"
  fi
  REVERT_MSG=""
  if [ "$ACTION" = "REVERTED" ]; then
    REVERT_MSG="
Your changes were REVERTED: ${REVERT_REASON}
The kernel files are back to their previous state."
  fi

  FEEDBACK_PROMPT="=== HARNESS FEEDBACK — Iteration $((ITERATION + 1)) ===
ACTION: ${ACTION}
COMPILE_STATUS: ${BENCH_COMPILE_STATUS}
BASELINE_TPS: ${BENCH_BASELINE_TPS} (starter kernels)
AGENT_TPS: ${BENCH_AGENT_TPS}
SPEEDUP: ${BENCH_SPEEDUP}x
BEST_SPEEDUP_SO_FAR: ${BEST_SPEEDUP}x
TIME_REMAINING: ${REMAINING}s (~$((REMAINING / 60)) minutes)
CONSECUTIVE_FAILURES: ${CONSECUTIVE_FAILURES}
${ERROR_CONTEXT}${REVERT_MSG}

Make ONE more focused edit to improve kernel performance.
Do NOT run bench.sh — the harness runs it automatically."

  # ── Step 7: Log ────────────────────────────────────────────────────
  echo "{\"iteration\":${ITERATION},\"action\":\"${ACTION}\",\"compile\":\"${BENCH_COMPILE_STATUS}\",\"speedup\":${BENCH_SPEEDUP},\"baseline_tps\":${BENCH_BASELINE_TPS},\"agent_tps\":${BENCH_AGENT_TPS},\"best_speedup\":${BEST_SPEEDUP},\"consecutive_failures\":${CONSECUTIVE_FAILURES},\"timestamp\":\"$(date -Iseconds)\",\"time_remaining\":${REMAINING}}" >> "${HARNESS_LOG}"

  if (( CONSECUTIVE_FAILURES >= 5 )); then
    echo "[harness] 5 consecutive failures; stopping"
    break
  fi

  ITERATION=$((ITERATION + 1))
done

set -e

# ==========================================================================
# FINALIZE
# ==========================================================================
echo "[harness] Checking out best commit (speedup=${BEST_SPEEDUP}x)..."
git checkout -q "${BEST_COMMIT}" -- kernels/ bindings.cpp 2>/dev/null || true

echo "[harness] Copying results back to agent_workspace/"
cp -a "${AGENT_DIR}/kernels/"* "${ARENA_ROOT}/agent_workspace/kernels/"
cp "${AGENT_DIR}/bindings.cpp" "${ARENA_ROOT}/agent_workspace/bindings.cpp"
rsync -a "${AGENT_DIR}/workspace/" "${ARENA_ROOT}/agent_workspace/workspace/" 2>/dev/null || true

rm -f "${CHECKSUM_FILE}" "/tmp/arena_checksums_new_$$"
rm -rf "${AGENT_DIR}"

echo "[harness] $(date --iso-8601=seconds) harness complete: ${ITERATION} iterations, best_speedup=${BEST_SPEEDUP}x"
exit 0
