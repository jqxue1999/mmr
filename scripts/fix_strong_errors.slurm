#!/bin/bash
#SBATCH --job-name=fix-strong
#SBATCH --output=logs/fix_strong_%j.log
#SBATCH --error=logs/fix_strong_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=30:00

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Set up HuggingFace cache
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

echo "============================================"
echo "FIXING STRONG MODEL ERRORS"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "============================================"

# Start vLLM server with larger context
echo "[$(date)] Starting vLLM server..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-Next-80B-A3B-Instruct" \
    --port 8010 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --enable-prefix-caching \
    --disable-log-requests \
    > vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[$(date)] vLLM PID: $VLLM_PID"

# Wait for server
echo "[$(date)] Waiting for server..."
SECONDS_WAITED=0
MAX_WAIT=600

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM died!"
        tail -30 vllm_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:8010/v1/models" 2>/dev/null | grep -q "Qwen3-Next-80B"; then
        echo "[$(date)] Server ready after ${SECONDS_WAITED}s!"
        break
    fi

    sleep 5
    SECONDS_WAITED=$((SECONDS_WAITED + 5))
done

if [ "$SECONDS_WAITED" -ge "$MAX_WAIT" ]; then
    echo "[$(date)] ERROR: Server failed to start"
    kill "$VLLM_PID" 2>/dev/null || true
    exit 1
fi

# Fix errors
echo "[$(date)] Fixing errors..."
uv run python scripts/02c_handle_long_context.py \
    --input data/strong_responses.jsonl \
    --output data/strong_responses_fixed.jsonl \
    --original data/sampled_conversations.jsonl \
    --api-base "http://localhost:8010/v1" \
    --model "Qwen/Qwen3-Next-80B-A3B-Instruct" \
    --role strong \
    --max-concurrent 8

# Check results
ERRORS=$(python3 -c "
import json
count = 0
with open('data/strong_responses_fixed.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_strong', '').startswith('[ERROR]'):
                count += 1
print(count)
")

echo "============================================"
echo "Remaining errors: $ERRORS (was 113)"
echo "============================================"

# Replace if successful
if [ "$ERRORS" -lt 113 ]; then
    cp data/strong_responses.jsonl data/strong_responses_with_errors.jsonl
    cp data/strong_responses_fixed.jsonl data/strong_responses.jsonl
    echo "Updated strong_responses.jsonl with fixed version"
fi

# Cleanup
kill "$VLLM_PID" 2>/dev/null || true
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Done!"