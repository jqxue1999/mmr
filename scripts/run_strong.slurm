#!/bin/bash
#SBATCH --job-name=mmr-strong
#SBATCH --output=logs/strong_%j.log
#SBATCH --error=logs/strong_%j.log
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# ============================================================
# Generate strong model (Qwen3-Next-80B-A3B-Instruct) responses
#
# Usage:
#   cd /home/jiaqi/Research/mmr
#   mkdir -p logs
#   sbatch scripts/run_strong.slurm
#
# Monitor:
#   tail -f logs/strong_<jobid>.log
#   squeue -u $USER
# ============================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# --- Configuration (edit these as needed) ---
MODEL="Qwen/Qwen3-Next-80B-A3B-Instruct"
PORT=8010
TP_SIZE=2                  # tensor parallel across 2 GPUs
MAX_CONCURRENT=8           # concurrent API requests
GPU_MEM_UTIL=0.90          # fraction of GPU memory for vLLM
MAX_MODEL_LEN=32768        # max context length
VLLM_TIMEOUT=600           # seconds to wait for vLLM startup

# --- Derived paths ---
API_BASE="http://localhost:${PORT}/v1"
INPUT_FILE="data/sampled_conversations.jsonl"
OUTPUT_FILE="data/strong_responses.jsonl"

echo "============================================"
echo "Job ID:       $SLURM_JOB_ID"
echo "Node:         $(hostname)"
echo "GPUs:         $SLURM_GPUS"
echo "Model:        $MODEL"
echo "Port:         $PORT"
echo "TP size:      $TP_SIZE"
echo "Project dir:  $PROJECT_DIR"
echo "============================================"

# --- Step 1: Start vLLM server in background ---
echo "[$(date)] Starting vLLM server..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --tensor-parallel-size "$TP_SIZE" \
    --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --disable-log-requests \
    2>&1 | sed 's/^/[vLLM] /' &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# --- Step 2: Wait for vLLM to be ready ---
echo "[$(date)] Waiting for vLLM server to be ready..."
SECONDS_WAITED=0
while ! curl -s "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "$MODEL"; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server process died!"
        exit 1
    fi
    if [ "$SECONDS_WAITED" -ge "$VLLM_TIMEOUT" ]; then
        echo "[$(date)] ERROR: vLLM server failed to start within ${VLLM_TIMEOUT}s"
        kill "$VLLM_PID" 2>/dev/null || true
        exit 1
    fi
    sleep 5
    SECONDS_WAITED=$((SECONDS_WAITED + 5))
    if [ $((SECONDS_WAITED % 30)) -eq 0 ]; then
        echo "[$(date)] Still waiting... (${SECONDS_WAITED}s)"
    fi
done
echo "[$(date)] vLLM server is ready! (took ${SECONDS_WAITED}s)"

# --- Step 3: Generate responses ---
echo "[$(date)] Starting response generation..."

uv run python scripts/02_generate_responses.py \
    --api-base "$API_BASE" \
    --model "$MODEL" \
    --role strong \
    --output "$OUTPUT_FILE" \
    --input "$INPUT_FILE" \
    --max-concurrent "$MAX_CONCURRENT"

echo "[$(date)] Response generation finished."

# --- Step 4: Retry any errors ---
ERROR_COUNT=$(python3 -c "
import json
count = 0
with open('$OUTPUT_FILE') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj['turns']:
            if t.get('resp_strong', '').startswith('[ERROR]'):
                count += 1
print(count)
")

if [ "$ERROR_COUNT" -gt 0 ]; then
    echo "[$(date)] Found $ERROR_COUNT errors, retrying..."
    for attempt in 1 2 3; do
        uv run python scripts/02b_retry_errors.py \
            --api-base "$API_BASE" \
            --model "$MODEL" \
            --role strong \
            --file "$OUTPUT_FILE"

        ERROR_COUNT=$(python3 -c "
import json
count = 0
with open('$OUTPUT_FILE') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj['turns']:
            if t.get('resp_strong', '').startswith('[ERROR]'):
                count += 1
print(count)
")
        if [ "$ERROR_COUNT" -eq 0 ]; then
            break
        fi
        echo "[$(date)] Still $ERROR_COUNT errors after retry attempt $attempt"
        sleep 10
    done
fi

echo "[$(date)] Final error count: $ERROR_COUNT"

# --- Step 5: Cleanup ---
echo "[$(date)] Shutting down vLLM server..."
kill "$VLLM_PID" 2>/dev/null || true
wait "$VLLM_PID" 2>/dev/null || true

echo "[$(date)] Done!"
echo "Output: $OUTPUT_FILE"
