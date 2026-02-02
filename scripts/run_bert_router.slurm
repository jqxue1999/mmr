#!/bin/bash
#SBATCH --job-name=bert-router
#SBATCH --output=logs/bert_router_%j.log
#SBATCH --error=logs/bert_router_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --gres=gpu:b200:1
#SBATCH --time=01:00:00
#SBATCH --account=qi855292.ucf

set -euo pipefail

BASE_DIR="/home/ji757406.ucf/mmr"
cd $BASE_DIR

module load cuda/12.9.1

export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Caches on blue
CACHE_BASE="/blue/qi855292.ucf/ji757406.ucf/cache"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/torch_inductor"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TORCH_HOME="/blue/qi855292.ucf/ji757406.ucf/torch_cache"

echo "============================================"
echo "ROUTELLM BASELINES (SW + MF + BERT)"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Started: $(date)"
echo "============================================"

mkdir -p logs

# Train all 3 RouteLLM routers: SW + MF + BERT
uv run python scripts/08_routellm_baselines.py \
    --epochs 5 \
    --batch-size 32 \
    --max-length 128 \
    --lr 2e-5 \
    --freeze-layers 8 \
    --patience 2 \
    --label-threshold 3 \
    --save-model data/bert_router.pt \
    --embedding-model all-MiniLM-L6-v2 \
    --gamma 0.5 \
    --mf-hidden-dim 128 \
    --mf-epochs 20 \
    --mf-lr 1e-3

echo ""
echo "============================================"
echo "[$(date)] ROUTELLM BASELINES COMPLETE!"
echo "Results:"
echo "  - data/routellm_results.json"
echo "  - data/bert_router.pt"
echo "  - plots/pareto_routellm.png"
echo "  - plots/pareto_all.png"
echo "============================================"

rm -rf "$TMPDIR" 2>/dev/null || true
