#!/bin/bash
#SBATCH --job-name=mmr-weak
#SBATCH --output=logs/weak_%j.log
#SBATCH --error=logs/weak_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1          # Only need 1 GPU for 0.6B model
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G                   # Much less memory needed
#SBATCH --time=2:00:00              # 2 hours should be plenty for weak model

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment with unique temp directory for this job
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Set up HuggingFace cache
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

# Clean up any old vLLM cache directories
rm -rf ~/.cache/vllm 2>/dev/null || true

echo "============================================"
echo "WEAK MODEL GENERATION RUN (FIXED)"
echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $(hostname)"
echo "Temp dir:     $TMPDIR"
echo "CUDA:         $(nvcc --version | head -1)"
echo "============================================"

# Configuration for weak model
MODEL="Qwen/Qwen3-0.6B"
PORT=8011                      # Different port from strong model
TP_SIZE=1                      # Single GPU for small model
MAX_CONCURRENT=64              # Can handle more concurrent requests
GPU_MEM_UTIL=0.90              # Can use more memory (smaller model)
MAX_MODEL_LEN=8192             # Same as strong model for consistency
MAX_NUM_SEQS=256               # Much larger batch size for small model
MAX_NUM_BATCHED_TOKENS=16384   # More tokens per batch

INPUT_FILE="data/sampled_conversations.jsonl"
OUTPUT_FILE="data/weak_responses.jsonl"

# Check GPU availability
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Count data
CONV_COUNT=$(wc -l < "$INPUT_FILE")
TURN_COUNT=$(python3 -c "
import json
total = 0
with open('$INPUT_FILE') as f:
    for line in f:
        conv = json.loads(line)
        total += sum(1 for msg in conv['conversation'] if msg['role'] == 'user')
print(total)
")

echo ""
echo "Processing $CONV_COUNT conversations, $TURN_COUNT turns"

# Start vLLM server
echo ""
echo "[$(date)] Starting vLLM server for weak model..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --enable-prefix-caching \
    --disable-log-requests \
    > vllm_stdout_${SLURM_JOB_ID}.log 2> vllm_stderr_${SLURM_JOB_ID}.log &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# Wait for server (should be fast for small model)
echo "[$(date)] Waiting for vLLM server..."
SECONDS_WAITED=0
MAX_WAIT=300  # 5 minutes max for small model

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server died!"
        echo "--- Last 30 lines of stderr ---"
        tail -30 vllm_stderr_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "$MODEL"; then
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
    echo "[$(date)] ERROR: Server failed to start"
    kill "$VLLM_PID" 2>/dev/null || true
    exit 1
fi

# Generate responses using the regular generation script (not streaming)
echo ""
echo "[$(date)] Starting generation..."
START_TIME=$(date +%s)

uv run python scripts/02_generate_responses.py \
    --api-base "http://localhost:${PORT}/v1" \
    --model "$MODEL" \
    --role weak \
    --output "$OUTPUT_FILE" \
    --input "$INPUT_FILE" \
    --max-concurrent "$MAX_CONCURRENT"

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))
DURATION_MIN=$((DURATION / 60))

echo "[$(date)] Generation completed in ${DURATION_MIN} minutes"

# Check for errors
ERROR_COUNT=$(python3 -c "
import json
count = 0
try:
    with open('$OUTPUT_FILE') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_weak', '').startswith('[ERROR]'):
                    count += 1
except:
    pass
print(count)
" 2>/dev/null || echo "0")

if [ "$ERROR_COUNT" -gt 0 ]; then
    echo "[$(date)] Found $ERROR_COUNT errors, retrying..."

    # Load original conversations for retry
    uv run python scripts/02b_retry_errors.py \
        --api-base "http://localhost:${PORT}/v1" \
        --model "$MODEL" \
        --role weak \
        --file "$OUTPUT_FILE" \
        --original "$INPUT_FILE"

    # Re-check error count
    ERROR_COUNT=$(python3 -c "
import json
count = 0
try:
    with open('$OUTPUT_FILE') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_weak', '').startswith('[ERROR]'):
                    count += 1
except:
    pass
print(count)
" 2>/dev/null || echo "0")
fi

# Statistics
COMPLETED_TURNS=$(python3 -c "
import json
total = 0
try:
    with open('$OUTPUT_FILE') as f:
        for line in f:
            obj = json.loads(line)
            total += len(obj.get('turns', []))
except:
    pass
print(total)
" 2>/dev/null || echo "0")

echo ""
echo "============================================"
echo "COMPLETION STATISTICS"
echo "============================================"
echo "Conversations: $CONV_COUNT"
echo "Expected turns: $TURN_COUNT"
echo "Completed turns: $COMPLETED_TURNS"
echo "Errors: $ERROR_COUNT"
echo "Time: ${DURATION_MIN} minutes"
if [ "$DURATION" -gt 0 ]; then
    THROUGHPUT=$(echo "scale=2; $COMPLETED_TURNS * 60 / $DURATION" | bc)
    echo "Throughput: $THROUGHPUT turns/minute"

    # Expected to be much faster than strong model
    if (( $(echo "$THROUGHPUT > 500" | bc -l) )); then
        echo "Performance: EXCELLENT (>500 turns/min)"
    elif (( $(echo "$THROUGHPUT > 300" | bc -l) )); then
        echo "Performance: GOOD (300-500 turns/min)"
    elif (( $(echo "$THROUGHPUT > 100" | bc -l) )); then
        echo "Performance: FAIR (100-300 turns/min)"
    else
        echo "Performance: SLOW (<100 turns/min)"
    fi
fi
echo "============================================"

# Cleanup
echo "[$(date)] Shutting down..."
kill "$VLLM_PID" 2>/dev/null || true

# Clean temp directory
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Done! Output: $OUTPUT_FILE"