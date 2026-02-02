#!/bin/bash
#SBATCH --job-name=judge-mmr
#SBATCH --output=logs/judge_%j.log
#SBATCH --error=logs/judge_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128gb
#SBATCH --gres=gpu:b200:1
#SBATCH --time=10:00:00
#SBATCH --account=qi855292.ucf

set -euo pipefail

# ===================
# Configuration
# ===================
MODEL_NAME="Qwen/Qwen3-Next-80B-A3B-Instruct"
PORT=8007
TP_SIZE=1
GPU_MEMORY_UTIL=0.95
MAX_MODEL_LEN=8192
BATCH_SIZE=4

BASE_DIR="/home/ji757406.ucf/mmr"
BLUE_DIR="/blue/qi855292.ucf/ji757406.ucf/mmr_results"

# ===================
# Setup Environment
# ===================
cd $BASE_DIR

module load cuda/12.9.1

export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# All caches on blue (persistent across jobs)
CACHE_BASE="/blue/qi855292.ucf/ji757406.ucf/cache"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torch_inductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export VLLM_CACHE_ROOT="$CACHE_BASE/vllm"

export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

echo "============================================"
echo "JUDGE EVALUATION"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Model: $MODEL_NAME"
echo "Started: $(date)"
echo "============================================"

# ===================
# Resolve data file paths (prefer blue storage)
# ===================
echo "[$(date)] Resolving data file paths..."

CONVERSATIONS="data/sampled_conversations.jsonl"
if [ ! -f "$CONVERSATIONS" ]; then
    CONVERSATIONS="$BLUE_DIR/sampled_conversations.jsonl"
fi

WEAK_FILE="$BLUE_DIR/weak_responses_fixed.jsonl"
if [ ! -f "$WEAK_FILE" ]; then
    WEAK_FILE="$BLUE_DIR/weak_responses.jsonl"
fi
if [ ! -f "$WEAK_FILE" ]; then
    WEAK_FILE="data/weak_responses.jsonl"
fi

STRONG_FILE="$BLUE_DIR/strong_responses_30b_fixed.jsonl"
if [ ! -f "$STRONG_FILE" ]; then
    STRONG_FILE="$BLUE_DIR/strong_responses.jsonl"
fi
if [ ! -f "$STRONG_FILE" ]; then
    STRONG_FILE="data/strong_responses.jsonl"
fi

echo "  Conversations: $CONVERSATIONS"
echo "  Weak responses: $WEAK_FILE"
echo "  Strong responses: $STRONG_FILE"

# Verify all files exist
for f in "$CONVERSATIONS" "$WEAK_FILE" "$STRONG_FILE"; do
    if [ ! -f "$f" ]; then
        echo "ERROR: File not found: $f"
        exit 1
    fi
done

# ===================
# Start vLLM Server
# ===================
echo ""
echo "[$(date)] Starting vLLM server..."
uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_NAME" \
    --port $PORT \
    --tensor-parallel-size $TP_SIZE \
    --gpu-memory-utilization $GPU_MEMORY_UTIL \
    --max-model-len $MAX_MODEL_LEN \
    --enable-chunked-prefill \
    --disable-log-requests \
    --trust-remote-code \
    > vllm_judge_${SLURM_JOB_ID}.log 2>&1 &

SERVER_PID=$!
echo "vLLM server PID: $SERVER_PID"

echo "Waiting for server to be ready..."
for i in $(seq 1 120); do
    if curl -s http://localhost:$PORT/health > /dev/null 2>&1; then
        echo "[$(date)] Server ready after $((i*5))s!"
        break
    fi
    if [ "$i" -eq 120 ]; then
        echo "ERROR: Server failed to start"
        kill $SERVER_PID 2>/dev/null || true
        exit 1
    fi
    sleep 5
done

# ===================
# Run Judge Evaluation
# ===================
echo ""
echo "[$(date)] Running pairwise comparison..."
uv run python scripts/03_judge_json.py \
    --api-base "http://localhost:$PORT/v1" \
    --model "$MODEL_NAME" \
    --conversations "$CONVERSATIONS" \
    --weak "$WEAK_FILE" \
    --strong "$STRONG_FILE" \
    --output data/judge_scores_pairwise.jsonl \
    --mode pairwise \
    --batch-size $BATCH_SIZE

echo ""
echo "[$(date)] Running individual scoring..."
uv run python scripts/03_judge_json.py \
    --api-base "http://localhost:$PORT/v1" \
    --model "$MODEL_NAME" \
    --conversations "$CONVERSATIONS" \
    --weak "$WEAK_FILE" \
    --strong "$STRONG_FILE" \
    --output data/judge_scores_individual.jsonl \
    --mode individual \
    --batch-size $BATCH_SIZE

# ===================
# Backup Results to Blue
# ===================
echo ""
echo "[$(date)] Backing up results to blue storage..."
cp data/judge_scores_pairwise.jsonl "$BLUE_DIR/"
cp data/judge_scores_individual.jsonl "$BLUE_DIR/"
echo "Backed up judge scores!"

# ===================
# Cleanup
# ===================
rm -f vllm_judge_${SLURM_JOB_ID}.log

# ===================
# Shutdown
# ===================
echo ""
echo "[$(date)] Shutting down vLLM server..."
kill $SERVER_PID 2>/dev/null || true
wait $SERVER_PID 2>/dev/null || true
rm -rf "$TMPDIR" 2>/dev/null || true

echo ""
echo "============================================"
echo "[$(date)] JUDGE COMPLETE!"
echo "Results on blue:"
echo "  - $BLUE_DIR/judge_scores_pairwise.jsonl"
echo "  - $BLUE_DIR/judge_scores_individual.jsonl"
echo "============================================"