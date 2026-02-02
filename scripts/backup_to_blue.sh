#!/bin/bash
# Script to backup MMR results to blue storage

BLUE_DIR="/blue/qi855292.ucf/ji757406.ucf/mmr_results"
DATA_DIR="/home/ji757406.ucf/mmr/data"

echo "Backing up MMR results to blue storage..."
echo "Timestamp: $(date)"

# Create blue directory if it doesn't exist
mkdir -p "$BLUE_DIR"

# Copy all response files
for file in weak_responses.jsonl strong_responses.jsonl strong_responses_80b.jsonl sampled_conversations.jsonl; do
    if [ -f "$DATA_DIR/$file" ]; then
        echo "Copying $file..."
        cp "$DATA_DIR/$file" "$BLUE_DIR/"

        # Also create timestamped backup
        TIMESTAMP=$(date +%Y%m%d_%H%M%S)
        cp "$DATA_DIR/$file" "$BLUE_DIR/${file}.${TIMESTAMP}"

        # Keep only last 3 timestamped backups
        ls -t "$BLUE_DIR/${file}."* 2>/dev/null | tail -n +4 | xargs rm -f 2>/dev/null
    fi
done

# Copy any judge results if they exist
if [ -f "$DATA_DIR/judge_scores.jsonl" ]; then
    cp "$DATA_DIR/judge_scores.jsonl" "$BLUE_DIR/"
fi

# Show current status
echo ""
echo "Files in blue storage:"
ls -lah "$BLUE_DIR" | grep -E "\.jsonl$"

echo ""
echo "Backup complete!"