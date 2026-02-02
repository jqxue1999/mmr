#!/bin/bash
# Script to collect data with HuggingFace cache on blue storage

set -euo pipefail

echo "=== Setting up environment for data collection ==="

# Set HuggingFace cache to blue storage
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_DATASETS_CACHE="/blue/qi855292.ucf/ji757406.ucf/datasets"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export HF_HUB_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

# Create cache directory if it doesn't exist
mkdir -p "$HF_HOME"

echo "HuggingFace cache directory: $HF_HOME"

# Check if data already exists
if [ -f "data/sampled_conversations.jsonl" ]; then
    echo "Warning: data/sampled_conversations.jsonl already exists!"
    echo "Do you want to overwrite it? (y/n)"
    read -r response
    if [ "$response" != "y" ]; then
        echo "Exiting without overwriting."
        exit 0
    fi
fi

# Run data collection script
echo "Starting data collection from WildChat-1M..."
echo "This will download the dataset to $HF_DATASETS_CACHE and sample 500 conversations."
echo ""

uv run python scripts/01_collect_data.py

echo ""
echo "Data collection complete!"

# Show statistics
if [ -f "data/sampled_conversations.jsonl" ]; then
    line_count=$(wc -l < data/sampled_conversations.jsonl)
    echo "Generated data/sampled_conversations.jsonl with $line_count conversations"

    # Count total user turns
    turn_count=$(uv run python -c "
import json
total = 0
with open('data/sampled_conversations.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        total += sum(1 for msg in obj['conversation'] if msg['role'] == 'user')
print(total)
" 2>/dev/null || echo "N/A")

    echo "Total user turns: $turn_count"
fi