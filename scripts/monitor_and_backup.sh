#!/bin/bash
# Monitor 30B generation and backup to blue storage periodically

BLUE_DIR="/blue/qi855292.ucf/ji757406.ucf/mmr_results"
OUTPUT_FILE="data/strong_responses.jsonl"
BLUE_BACKUP="$BLUE_DIR/strong_responses_30b_partial.jsonl"

echo "Starting monitoring and backup of 30B generation..."
echo "Will backup every 2 minutes"
echo ""

while true; do
    if [ -f "$OUTPUT_FILE" ]; then
        LINES=$(wc -l < "$OUTPUT_FILE" 2>/dev/null || echo "0")
        SIZE=$(ls -lah "$OUTPUT_FILE" 2>/dev/null | awk '{print $5}')

        # Backup to blue
        cp "$OUTPUT_FILE" "$BLUE_BACKUP" 2>/dev/null

        # Display progress
        echo "[$(date '+%H:%M:%S')] Progress: $LINES/2000 conversations ($SIZE) - Backed up to blue"

        # Check if complete
        if [ "$LINES" -ge 2000 ]; then
            echo "Generation complete!"
            cp "$OUTPUT_FILE" "$BLUE_DIR/strong_responses_30b.jsonl"
            cp "$OUTPUT_FILE" "$BLUE_DIR/strong_responses.jsonl"
            echo "Final backup complete"
            break
        fi

        # Check if job is still running
        if ! squeue --me | grep -q "strong-30b"; then
            echo "Job finished or failed"
            # Final backup
            cp "$OUTPUT_FILE" "$BLUE_DIR/strong_responses_30b_final.jsonl" 2>/dev/null
            break
        fi
    else
        echo "[$(date '+%H:%M:%S')] Waiting for output file..."
    fi

    sleep 120  # Wait 2 minutes
done

echo "Monitoring stopped"