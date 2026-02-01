#!/bin/bash
# Initialize mmr project environment on a new server.
#
# Prerequisites:
#   - uv installed (curl -LsSf https://astral.sh/uv/install.sh | sh)
#   - CUDA available (nvidia-smi)
#
# Usage:
#   cd /path/to/mmr
#   bash setup.sh

set -euo pipefail

echo "=== mmr environment setup ==="

# Check uv
if ! command -v uv &>/dev/null; then
    echo "uv not found. Installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv version: $(uv --version)"

# Check GPU
if command -v nvidia-smi &>/dev/null; then
    echo "GPUs:"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
else
    echo "WARNING: nvidia-smi not found, GPU may not be available"
fi

# Create venv and install dependencies
echo ""
echo "Creating virtual environment and installing dependencies..."
uv sync

# Create directories
mkdir -p data logs

# Verify
echo ""
echo "=== Verification ==="
uv run python -c "import vllm; print(f'vllm: {vllm.__version__}')"
uv run python -c "import datasets; print(f'datasets: {datasets.__version__}')"
uv run python -c "import torch; print(f'torch: {torch.__version__}, cuda: {torch.cuda.is_available()}')"

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Copy data/ from old server (sampled_conversations.jsonl, weak_responses.jsonl)"
echo "  2. Run strong model:"
echo "     sbatch scripts/run_strong.slurm"
echo "  3. Or run manually:"
echo "     uv run python -m vllm.entrypoints.openai.api_server \\"
echo "         --model Qwen/Qwen3-Next-80B-A3B-Instruct --port 8010 --tensor-parallel-size 2"
echo "     uv run python scripts/02_generate_responses.py \\"
echo "         --api-base http://localhost:8010/v1 \\"
echo "         --model Qwen/Qwen3-Next-80B-A3B-Instruct \\"
echo "         --role strong --output data/strong_responses.jsonl"
