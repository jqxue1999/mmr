#!/bin/bash
#SBATCH --job-name=fix-strong-2gpu
#SBATCH --output=logs/fix_strong_2gpu_%j.log
#SBATCH --error=logs/fix_strong_2gpu_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:2          # 2 GPUs for 80B model
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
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
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

echo "============================================"
echo "FIXING STRONG MODEL ERRORS WITH 2 GPUs"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPUs allocated:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================"

# Count current errors
INITIAL_ERRORS=$(python3 -c "
import json
count = 0
with open('data/strong_responses.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_strong', '').startswith('[ERROR]'):
                count += 1
print(count)
")

echo "Current errors to fix: $INITIAL_ERRORS"
echo ""

# Start vLLM server with 2 GPUs and larger context
echo "[$(date)] Starting vLLM server with 2 GPUs..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-Next-80B-A3B-Instruct" \
    --port 8010 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 16384 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --enable-prefix-caching \
    --disable-log-requests \
    > vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# Wait for server with longer timeout for 2-GPU setup
echo "[$(date)] Waiting for vLLM server to start (may take 2-4 minutes)..."
SECONDS_WAITED=0
MAX_WAIT=600

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server process died!"
        echo "--- Last 50 lines of vLLM log ---"
        tail -50 vllm_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:8010/v1/models" 2>/dev/null | grep -q "Qwen3-Next-80B"; then
        echo "[$(date)] vLLM server ready after ${SECONDS_WAITED}s!"
        break
    fi

    sleep 5
    SECONDS_WAITED=$((SECONDS_WAITED + 5))

    if [ $((SECONDS_WAITED % 30)) -eq 0 ]; then
        echo "[$(date)] Still waiting... (${SECONDS_WAITED}s)"
    fi
done

if [ "$SECONDS_WAITED" -ge "$MAX_WAIT" ]; then
    echo "[$(date)] ERROR: Server failed to start within ${MAX_WAIT}s"
    kill "$VLLM_PID" 2>/dev/null || true
    exit 1
fi

# Test the server
echo "[$(date)] Testing server..."
curl -s "http://localhost:8010/v1/models" | python3 -m json.tool | head -10

# Fix errors using the long context handler
echo ""
echo "[$(date)] Starting error correction..."
echo "Using 16384 token context (2x original)"

uv run python scripts/02c_handle_long_context.py \
    --input data/strong_responses.jsonl \
    --output data/strong_responses_fixed.jsonl \
    --original data/sampled_conversations.jsonl \
    --api-base "http://localhost:8010/v1" \
    --model "Qwen/Qwen3-Next-80B-A3B-Instruct" \
    --role strong \
    --max-concurrent 16

# Check results
REMAINING_ERRORS=$(python3 -c "
import json
count = 0
try:
    with open('data/strong_responses_fixed.jsonl') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_strong', '').startswith('[ERROR]'):
                    count += 1
except:
    count = -1
print(count)
")

echo ""
echo "============================================"
echo "RESULTS"
echo "============================================"
echo "Initial errors: $INITIAL_ERRORS"
echo "Remaining errors: $REMAINING_ERRORS"

if [ "$REMAINING_ERRORS" -ge 0 ] && [ "$REMAINING_ERRORS" -lt "$INITIAL_ERRORS" ]; then
    FIXED=$((INITIAL_ERRORS - REMAINING_ERRORS))
    echo "Successfully fixed: $FIXED errors"

    # Backup original and replace with fixed version
    echo ""
    echo "Creating backup and updating main file..."
    cp data/strong_responses.jsonl data/strong_responses_with_errors.jsonl
    cp data/strong_responses_fixed.jsonl data/strong_responses.jsonl
    echo "✅ Updated data/strong_responses.jsonl with fixed version"
    echo "📁 Original backed up to data/strong_responses_with_errors.jsonl"
else
    echo "❌ Error correction failed or no improvement"
fi

echo "============================================"

# Cleanup
echo ""
echo "[$(date)] Shutting down vLLM server..."
kill "$VLLM_PID" 2>/dev/null || true
wait "$VLLM_PID" 2>/dev/null || true

# Clean temp directory
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Job completed!"