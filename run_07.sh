#!/bin/bash
cd /home/ji757406.ucf/mmr
uv run python scripts/07_heuristic_routers.py 2>&1
echo "EXIT_CODE=$?"
