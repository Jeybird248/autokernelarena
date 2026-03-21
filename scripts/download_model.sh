#!/bin/bash
# =============================================================================
# download_model.sh — Download LLM to /home (flock works), then rsync to /fast
# =============================================================================
# Runs as a Condor job via download_model.sub.
#
# Usage:
#   bash scripts/download_model.sh                              # default model
#   bash scripts/download_model.sh meta-llama/Llama-3.2-1B     # custom model
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

MODEL_ID="${1:-${ARENA_MODEL_ID:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}}"

# Download to /home (supports flock)
HOME_HF_CACHE="${HOME}/hf_cache_download"
# Final destination on fast storage
FAST_HF_CACHE="/fast/${USER}/hf_cache"

echo "========================================="
echo " Download model: ${MODEL_ID}"
echo " Host: $(hostname)"
echo " Date: $(date -Iseconds)"
echo "========================================="
echo "  Download to: ${HOME_HF_CACHE}"
echo "  Copy to:     ${FAST_HF_CACHE}"
echo ""

mkdir -p "${HOME_HF_CACHE}" "${FAST_HF_CACHE}"

# Step 1: Download to /home
echo "[1/2] Downloading to ${HOME_HF_CACHE}..."
HF_HOME="${HOME_HF_CACHE}" python -c "
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
import os

model_id = '${MODEL_ID}'
cache_dir = os.environ['HF_HOME']

print(f'Downloading {model_id} to {cache_dir}...')
snapshot_download(model_id, cache_dir=os.path.join(cache_dir, 'hub'))

print('Verifying tokenizer loads...')
tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
print(f'Tokenizer OK: vocab_size={tok.vocab_size}')
print('Download complete.')
"

# Step 2: Copy to /fast
echo ""
echo "[2/2] Copying to ${FAST_HF_CACHE}..."
cp -a "${HOME_HF_CACHE}/." "${FAST_HF_CACHE}/"

echo ""
echo "========================================="
echo " Model ready at ${FAST_HF_CACHE}"
echo " Date: $(date -Iseconds)"
echo "========================================="
echo "Set: export HF_HOME=${FAST_HF_CACHE}"
