#!/bin/bash
#SBATCH --job-name=mmr-router
#SBATCH --output=logs/mmr_router_%j.log
#SBATCH --error=logs/mmr_router_%j.err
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
echo "MMR: Feature-Only + Feature-BERT Routers"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Started: $(date)"
echo "============================================"

mkdir -p logs

# Run all routers: Feature-Only (sklearn) + Feature-BERT (BERT+features)
uv run python scripts/09_mmr_router.py \
    --mode all \
    --epochs 10 \
    --batch-size 32 \
    --max-length 128 \
    --lr 2e-5 \
    --freeze-layers 8 \
    --patience 3 \
    --label-threshold 3 \
    --save-model data/feat_bert_model.pt

echo ""
echo "============================================"
echo "[$(date)] MMR ROUTERS COMPLETE!"
echo "Results:"
echo "  - data/mmr_results.json"
echo "  - data/feat_bert_model.pt"
echo "  - plots/pareto_mmr.png"
echo "============================================"

rm -rf "$TMPDIR" 2>/dev/null || true
