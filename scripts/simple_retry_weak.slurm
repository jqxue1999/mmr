#!/bin/bash
#SBATCH --job-name=retry-weak
#SBATCH --output=logs/retry_weak_%j.log
#SBATCH --error=logs/retry_weak_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=15:00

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
echo "SIMPLE RETRY FOR WEAK MODEL ERRORS"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "============================================"

# Count current errors
INITIAL_ERRORS=$(python3 -c "
import json
count = 0
with open('data/weak_responses_fixed.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_weak', '').startswith('[ERROR]'):
                count += 1
print(count)
")

echo "Current errors: $INITIAL_ERRORS"

if [ "$INITIAL_ERRORS" -eq 0 ]; then
    echo "No errors to fix!"
    exit 0
fi

# Start vLLM server
echo "[$(date)] Starting vLLM server..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-0.6B" \
    --port 8011 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 \
    --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --enable-prefix-caching \
    --disable-log-requests \
    > vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# Wait for server
echo "[$(date)] Waiting for vLLM server..."
SECONDS_WAITED=0
MAX_WAIT=300

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server died!"
        tail -30 vllm_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:8011/v1/models" 2>/dev/null | grep -q "Qwen3-0.6B"; then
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

# Use existing retry script with lower concurrency
echo ""
echo "[$(date)] Retrying errors with reduced concurrency..."

# First backup current file
cp data/weak_responses_fixed.jsonl data/weak_responses_backup.jsonl

# Run retry with lower concurrency
uv run python scripts/02b_retry_errors.py \
    --api-base "http://localhost:8011/v1" \
    --model "Qwen/Qwen3-0.6B" \
    --role weak \
    --file data/weak_responses_fixed.jsonl \
    --original data/sampled_conversations.jsonl \
    --max-concurrent 8

# Check results
FINAL_ERRORS=$(python3 -c "
import json
count = 0
with open('data/weak_responses_fixed.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_weak', '').startswith('[ERROR]'):
                count += 1
print(count)
")

echo ""
echo "============================================"
echo "RESULTS"
echo "============================================"
echo "Initial errors: $INITIAL_ERRORS"
echo "Final errors: $FINAL_ERRORS"

if [ "$FINAL_ERRORS" -lt "$INITIAL_ERRORS" ]; then
    FIXED=$((INITIAL_ERRORS - FINAL_ERRORS))
    echo "Successfully fixed: $FIXED errors"

    # Replace main file if better
    cp data/weak_responses_fixed.jsonl data/weak_responses.jsonl
    echo "✅ Updated weak_responses.jsonl"
else
    echo "❌ No improvement"
    # Restore backup
    cp data/weak_responses_backup.jsonl data/weak_responses_fixed.jsonl
fi

# Cleanup
kill "$VLLM_PID" 2>/dev/null || true
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Done!"