#!/bin/bash
#SBATCH --job-name=fix-errors
#SBATCH --output=logs/fix_errors_%j.log
#SBATCH --error=logs/fix_errors_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2:00:00

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# All caches on blue (persistent across jobs, no scratch permission issues)
CACHE_BASE="/blue/qi855292.ucf/ji757406.ucf/cache"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torch_inductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export VLLM_CACHE_ROOT="$CACHE_BASE/vllm"

export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

BLUE_DIR="/blue/qi855292.ucf/ji757406.ucf/mmr_results"

echo "============================================"
echo "FIXING ERRORS - Strong (30B) + Weak (0.6B)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Started: $(date)"
echo "============================================"

# ===== Step 1: Fix Strong Model (30B) Errors =====
echo ""
echo "[$(date)] === Step 1: Fix Strong Model (30B) Errors ==="
echo "Starting vLLM for Qwen3-30B-A3B-Instruct-2507 with max-model-len=16384..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-30B-A3B-Instruct-2507" \
    --port 8006 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --enable-chunked-prefill \
    --disable-log-requests \
    --trust-remote-code \
    > vllm_fix_strong_${SLURM_JOB_ID}.log 2>&1 &

STRONG_PID=$!
echo "vLLM PID: $STRONG_PID"

# Wait for server
echo "Waiting for server (up to 600s)..."
for i in $(seq 1 120); do
    if curl -s http://localhost:8006/health > /dev/null 2>&1; then
        echo "[$(date)] Server ready after $((i*5))s!"
        break
    fi
    if [ "$i" -eq 120 ]; then
        echo "ERROR: Server failed to start after 600s"
        kill $STRONG_PID 2>/dev/null || true
        exit 1
    fi
    sleep 5
done

echo "[$(date)] Retrying strong model errors..."
uv run python scripts/02b_retry_errors.py \
    --api-base "http://localhost:8006/v1" \
    --model "Qwen/Qwen3-30B-A3B-Instruct-2507" \
    --role strong \
    --file data/strong_responses.jsonl

echo "[$(date)] Stopping strong model server..."
kill $STRONG_PID 2>/dev/null || true
wait $STRONG_PID 2>/dev/null || true
sleep 5

# ===== Step 2: Fix Weak Model (0.6B) Errors =====
echo ""
echo "[$(date)] === Step 2: Fix Weak Model (0.6B) Errors ==="
echo "Starting vLLM for Qwen3-0.6B with max-model-len=16384..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-0.6B" \
    --port 8006 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 16384 \
    --enable-chunked-prefill \
    --disable-log-requests \
    --trust-remote-code \
    > vllm_fix_weak_${SLURM_JOB_ID}.log 2>&1 &

WEAK_PID=$!
echo "vLLM PID: $WEAK_PID"

echo "Waiting for server (up to 300s)..."
for i in $(seq 1 60); do
    if curl -s http://localhost:8006/health > /dev/null 2>&1; then
        echo "[$(date)] Server ready after $((i*5))s!"
        break
    fi
    if [ "$i" -eq 60 ]; then
        echo "ERROR: Server failed to start after 300s"
        kill $WEAK_PID 2>/dev/null || true
        exit 1
    fi
    sleep 5
done

echo "[$(date)] Retrying weak model errors..."
uv run python scripts/02b_retry_errors.py \
    --api-base "http://localhost:8006/v1" \
    --model "Qwen/Qwen3-0.6B" \
    --role weak \
    --file data/weak_responses.jsonl

echo "[$(date)] Stopping weak model server..."
kill $WEAK_PID 2>/dev/null || true
wait $WEAK_PID 2>/dev/null || true

# ===== Step 3: Verify Results =====
echo ""
echo "============================================"
echo "[$(date)] VERIFICATION"
echo "============================================"

python3 -c "
import json

for role, filename in [('strong', 'data/strong_responses.jsonl'), ('weak', 'data/weak_responses.jsonl')]:
    errors = 0
    total = 0
    with open(filename) as f:
        for line in f:
            data = json.loads(line)
            for turn in data['turns']:
                total += 1
                if turn.get(f'resp_{role}', '').startswith('[ERROR]'):
                    errors += 1
    print(f'{role}: {errors}/{total} errors remaining ({errors/total*100:.2f}%)')
"

# ===== Step 4: Backup =====
echo ""
echo "[$(date)] Backing up to blue storage..."
cp data/strong_responses.jsonl "$BLUE_DIR/strong_responses_30b_fixed.jsonl"
cp data/weak_responses.jsonl "$BLUE_DIR/weak_responses_fixed.jsonl"
echo "Backed up!"

# ===== Step 4b: Cleanup login node (data safe on blue) =====
echo "[$(date)] Cleaning up login node response files..."
rm -f data/strong_responses.jsonl data/weak_responses.jsonl
rm -f vllm_fix_strong_${SLURM_JOB_ID}.log vllm_fix_weak_${SLURM_JOB_ID}.log
echo "Cleaned! Response files only on blue now."

# ===== Step 5: Auto-submit Judge =====
echo ""
echo "[$(date)] Submitting judge job..."
JUDGE_JOB=$(sbatch scripts/run_judge.slurm | awk '{print $4}')
echo "Judge job submitted: $JUDGE_JOB"

# Cleanup
rm -rf "$TMPDIR" 2>/dev/null || true

echo ""
echo "============================================"
echo "[$(date)] COMPLETE!"
echo "Monitor judge: squeue -j $JUDGE_JOB"
echo "============================================"