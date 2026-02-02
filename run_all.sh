#!/bin/bash
set -e
cd /home/ji757406.ucf/mmr

echo "=== Step 1: uv sync ==="
uv sync 2>&1

echo "=== Step 2: Running 07_heuristic_routers.py ==="
uv run python scripts/07_heuristic_routers.py 2>&1

echo "=== Step 3: Running 08_routellm_baselines.py ==="
uv run python scripts/08_routellm_baselines.py 2>&1

echo "=== ALL DONE ==="
