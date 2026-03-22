#!/bin/bash
# =============================================================================
# parse_bench.sh — Extract benchmark metrics from bench.sh output
# =============================================================================
# Source this file, then call: parse_bench_log <logfile>
# Sets these shell variables:
#   BENCH_COMPILE_STATUS  — PASS | FAIL | UNKNOWN
#   BENCH_SPEEDUP         — e.g. "1.104" (float string)
#   BENCH_BASELINE_TPS    — e.g. "65.46"
#   BENCH_AGENT_TPS       — e.g. "72.25"
#   BENCH_COMPILE_ERROR   — last 20 lines before FAIL (empty if PASS)
#   BENCH_KERNEL_STATUS   — e.g. "RMSNORM=ACTIVE ROTARY_EMBEDDING=ACTIVE ..."
# =============================================================================

parse_bench_log() {
  local logfile="$1"

  # Defaults
  BENCH_COMPILE_STATUS="UNKNOWN"
  BENCH_SPEEDUP="0"
  BENCH_BASELINE_TPS="0"
  BENCH_AGENT_TPS="0"
  BENCH_COMPILE_ERROR=""
  BENCH_KERNEL_STATUS=""

  if [ ! -f "$logfile" ]; then
    BENCH_COMPILE_STATUS="NO_LOG"
    return 1
  fi

  # Extract metrics
  BENCH_COMPILE_STATUS="$(grep -oP 'COMPILE_STATUS=\K\w+' "$logfile" | tail -1)"
  BENCH_COMPILE_STATUS="${BENCH_COMPILE_STATUS:-UNKNOWN}"

  BENCH_SPEEDUP="$(grep -oP 'SPEEDUP\s*=\s*\K[0-9.]+' "$logfile" | tail -1)"
  BENCH_SPEEDUP="${BENCH_SPEEDUP:-0}"

  BENCH_BASELINE_TPS="$(grep -oP 'BASELINE_TPS\s*=\s*\K[0-9.]+' "$logfile" | tail -1)"
  BENCH_BASELINE_TPS="${BENCH_BASELINE_TPS:-0}"

  BENCH_AGENT_TPS="$(grep -oP 'AGENT_TPS\s*=\s*\K[0-9.]+' "$logfile" | tail -1)"
  BENCH_AGENT_TPS="${BENCH_AGENT_TPS:-0}"

  # Extract kernel status lines
  BENCH_KERNEL_STATUS="$(grep -oP 'KERNEL_\K\S+=\S+' "$logfile" | tr '\n' ' ')"

  # If compilation failed, grab the error context
  if [ "$BENCH_COMPILE_STATUS" = "FAIL" ]; then
    BENCH_COMPILE_ERROR="$(grep -B20 'COMPILE_STATUS=FAIL' "$logfile" | head -20)"
  fi

  return 0
}
