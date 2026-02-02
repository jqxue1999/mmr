#!/bin/bash
#SBATCH --job-name=strong-30b
#SBATCH --output=logs/strong_30b_%j.log
#SBATCH --error=logs/strong_30b_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1          # 30B model should fit on 1 GPU
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment with unique temp directory
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Set up HuggingFace cache
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

# Clean up any old vLLM cache
rm -rf ~/.cache/vllm 2>/dev/null || true

echo "============================================"
echo "STRONG MODEL (30B) GENERATION"
echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $(hostname)"
echo "Temp dir:     $TMPDIR"
echo "CUDA:         $(nvcc --version | head -1)"
echo "============================================"

# Configuration
MODEL="Qwen/Qwen3-30B-A3B-Instruct-2507"
PORT=8010
TP_SIZE=1                      # Single GPU for 30B
MAX_CONCURRENT=32              # Higher than 80B since it's faster
GPU_MEM_UTIL=0.90              # Can use more memory with smaller model
MAX_MODEL_LEN=8192             # Same as before
MAX_NUM_SEQS=128               # More parallel sequences
MAX_NUM_BATCHED_TOKENS=8192

INPUT_FILE="data/sampled_conversations.jsonl"
OUTPUT_FILE="data/strong_responses.jsonl"

# Check GPU
echo ""
echo "GPU Information:"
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
echo "[$(date)] Starting vLLM server for 30B model..."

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

# Wait for server
echo "[$(date)] Waiting for vLLM server..."
SECONDS_WAITED=0
MAX_WAIT=600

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

# Generate responses using streaming version for real-time saving
echo ""
echo "[$(date)] Starting generation..."
START_TIME=$(date +%s)

uv run python scripts/02_generate_streaming.py \
    --api-base "http://localhost:${PORT}/v1" \
    --model "$MODEL" \
    --role strong \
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
                if t.get('resp_strong', '').startswith('[ERROR]'):
                    count += 1
except:
    pass
print(count)
" 2>/dev/null || echo "0")

if [ "$ERROR_COUNT" -gt 0 ]; then
    echo "[$(date)] Found $ERROR_COUNT errors, attempting retry..."

    # Try to fix errors with larger context
    echo "[$(date)] Retrying with 16K context..."

    # Restart server with larger context
    kill "$VLLM_PID" 2>/dev/null || true
    sleep 5

    uv run python -m vllm.entrypoints.openai.api_server \
        --model "$MODEL" \
        --port "$PORT" \
        --tensor-parallel-size "$TP_SIZE" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-model-len 16384 \
        --max-num-seqs 64 \
        --max-num-batched-tokens 8192 \
        --enable-prefix-caching \
        --disable-log-requests \
        > vllm_retry_${SLURM_JOB_ID}.log 2>&1 &

    VLLM_PID=$!
    echo "[$(date)] Restarted vLLM with 16K context, PID: $VLLM_PID"

    # Wait for restart
    sleep 60

    # Run the fix script
    uv run python scripts/02c_handle_long_context.py \
        --input "$OUTPUT_FILE" \
        --output "${OUTPUT_FILE}.fixed" \
        --original "$INPUT_FILE" \
        --api-base "http://localhost:${PORT}/v1" \
        --model "$MODEL" \
        --role strong \
        --max-concurrent 16

    # Check if fix was successful
    FIXED_ERRORS=$(python3 -c "
import json
count = 0
try:
    with open('${OUTPUT_FILE}.fixed') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_strong', '').startswith('[ERROR]'):
                    count += 1
except:
    count = -1
print(count)
" 2>/dev/null || echo "-1")

    if [ "$FIXED_ERRORS" -ge 0 ] && [ "$FIXED_ERRORS" -lt "$ERROR_COUNT" ]; then
        echo "[$(date)] Reduced errors from $ERROR_COUNT to $FIXED_ERRORS"
        mv "$OUTPUT_FILE" "${OUTPUT_FILE}.with_errors"
        mv "${OUTPUT_FILE}.fixed" "$OUTPUT_FILE"
    fi
fi

# Final statistics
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

FINAL_ERRORS=$(python3 -c "
import json
count = 0
try:
    with open('$OUTPUT_FILE') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_strong', '').startswith('[ERROR]'):
                    count += 1
except:
    pass
print(count)
" 2>/dev/null || echo "0")

echo ""
echo "============================================"
echo "COMPLETION STATISTICS"
echo "============================================"
echo "Model: $MODEL"
echo "Conversations: $CONV_COUNT"
echo "Expected turns: $TURN_COUNT"
echo "Completed turns: $COMPLETED_TURNS"
echo "Final errors: $FINAL_ERRORS"
echo "Time: ${DURATION_MIN} minutes"
if [ "$DURATION" -gt 0 ]; then
    THROUGHPUT=$(echo "scale=2; $COMPLETED_TURNS * 60 / $DURATION" | bc)
    echo "Throughput: $THROUGHPUT turns/minute"
fi
echo "============================================"

# Cleanup
echo "[$(date)] Shutting down..."
kill "$VLLM_PID" 2>/dev/null || true

# Clean temp directory
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Done! Output: $OUTPUT_FILE"