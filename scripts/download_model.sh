#!/bin/bash
# =============================================================================
# download_model.sh — Download the LLM to /home (with flock), then copy to /fast
# =============================================================================
# /fast doesn't support flock which HuggingFace Hub needs for downloads.
# So we download to /home first, then rsync to /fast.
#
# Usage:
#   bash scripts/download_model.sh                              # default model
#   bash scripts/download_model.sh meta-llama/Llama-3.2-1B     # custom model
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/config.sh"

MODEL_ID="${1:-${ARENA_MODEL_ID:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}}"

# Download location (supports flock)
HOME_HF_CACHE="${HOME}/hf_cache_download"
# Final location (fast storage)
FAST_HF_CACHE="/fast/${USER}/hf_cache"

echo "========================================="
echo " Download model: ${MODEL_ID}"
echo "========================================="
echo "  Download to: ${HOME_HF_CACHE}"
echo "  Copy to:     ${FAST_HF_CACHE}"
echo ""

mkdir -p "${HOME_HF_CACHE}" "${FAST_HF_CACHE}"

# Step 1: Download to /home (supports flock)
echo "[1/2] Downloading to ${HOME_HF_CACHE}..."
HF_HOME="${HOME_HF_CACHE}" python3 -c "
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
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
echo "[2/2] Syncing to ${FAST_HF_CACHE}..."
rsync -a --info=progress2 "${HOME_HF_CACHE}/" "${FAST_HF_CACHE}/"

echo ""
echo "========================================="
echo " Model ready at ${FAST_HF_CACHE}"
echo "========================================="
echo ""
echo "Set: export HF_HOME=${FAST_HF_CACHE}"
