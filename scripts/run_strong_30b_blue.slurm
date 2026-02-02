#!/bin/bash
#SBATCH --job-name=strong-30b-blue
#SBATCH --output=logs/strong_30b_blue_%j.log
#SBATCH --error=logs/strong_30b_blue_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Blue storage directory
BLUE_DIR="/blue/qi855292.ucf/ji757406.ucf/mmr_results"
mkdir -p "$BLUE_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Set up HuggingFace cache
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

echo "============================================"
echo "STRONG MODEL (30B) - SAVING TO BLUE STORAGE"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Blue storage: $BLUE_DIR"
echo "============================================"

# Configuration
MODEL="Qwen/Qwen3-30B-A3B-Instruct-2507"
PORT=8010
TP_SIZE=1
MAX_CONCURRENT=32
GPU_MEM_UTIL=0.90
MAX_MODEL_LEN=8192
MAX_NUM_SEQS=128
MAX_NUM_BATCHED_TOKENS=8192

INPUT_FILE="data/sampled_conversations.jsonl"
OUTPUT_FILE="data/strong_responses.jsonl"
BLUE_OUTPUT="$BLUE_DIR/strong_responses_30b.jsonl"

# Check GPU
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Count data
CONV_COUNT=$(wc -l < "$INPUT_FILE")
echo "Processing $CONV_COUNT conversations"

# Start vLLM server
echo "[$(date)] Starting vLLM server..."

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
    > vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# Wait for server
echo "[$(date)] Waiting for vLLM server..."
SECONDS_WAITED=0
MAX_WAIT=600

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server died!"
        tail -30 vllm_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "30B"; then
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

# Generate responses
echo "[$(date)] Starting generation..."
START_TIME=$(date +%s)

# Use streaming version for real-time saving
uv run python scripts/02_generate_streaming.py \
    --api-base "http://localhost:${PORT}/v1" \
    --model "$MODEL" \
    --role strong \
    --output "$OUTPUT_FILE" \
    --input "$INPUT_FILE" \
    --max-concurrent "$MAX_CONCURRENT" &

GENERATE_PID=$!

# Monitor and backup periodically
while kill -0 "$GENERATE_PID" 2>/dev/null; do
    sleep 60
    if [ -f "$OUTPUT_FILE" ]; then
        # Copy current progress to blue storage
        cp "$OUTPUT_FILE" "$BLUE_OUTPUT.tmp" 2>/dev/null || true
        LINES=$(wc -l < "$OUTPUT_FILE" 2>/dev/null || echo "0")
        echo "[$(date)] Progress: $LINES/2000 conversations saved to blue"
    fi
done

# Wait for completion
wait "$GENERATE_PID"

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

# Final copy to blue storage
cp "$OUTPUT_FILE" "$BLUE_OUTPUT"
echo "[$(date)] Final output saved to $BLUE_OUTPUT"

# Also keep a copy as strong_responses.jsonl
cp "$OUTPUT_FILE" "$BLUE_DIR/strong_responses.jsonl"

# Check for errors
ERROR_COUNT=$(python3 -c "
import json
count = 0
with open('$OUTPUT_FILE') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_strong', '').startswith('[ERROR]'):
                count += 1
print(count)
")

echo ""
echo "============================================"
echo "COMPLETION STATISTICS"
echo "============================================"
echo "Duration: $((DURATION / 60)) minutes"
echo "Errors: $ERROR_COUNT"
echo "Output saved to:"
echo "  - Local: $OUTPUT_FILE"
echo "  - Blue: $BLUE_OUTPUT"
echo "============================================"

# Cleanup
kill "$VLLM_PID" 2>/dev/null || true
rm -rf "$TMPDIR" 2>/dev/null || true

echo "[$(date)] Done!"