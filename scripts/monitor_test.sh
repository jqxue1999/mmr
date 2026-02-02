#!/bin/bash
# Monitor the test job

JOB_ID="${1:-24201829}"
LOG_FILE="logs/test_${JOB_ID}.log"

echo "Monitoring Job $JOB_ID"
echo "Log file: $LOG_FILE"
echo "Press Ctrl+C to stop monitoring"
echo "=" | awk '{printf "%70s\n",$0}' | tr ' ' '='

while true; do
    # Check job status
    STATUS=$(squeue -j $JOB_ID --noheader --format="%T" 2>/dev/null)

    if [ -z "$STATUS" ]; then
        echo "[$(date '+%H:%M:%S')] Job completed or not found"
        if [ -f "$LOG_FILE" ]; then
            echo "Final log tail:"
            tail -20 "$LOG_FILE"
        fi
        break
    fi

    echo "[$(date '+%H:%M:%S')] Status: $STATUS"

    if [ "$STATUS" = "RUNNING" ] || [ "$STATUS" = "R" ]; then
        if [ -f "$LOG_FILE" ]; then
            # Show recent activity
            echo "Recent log (last 5 lines):"
            tail -5 "$LOG_FILE" | sed 's/^/  /'

            # Check for errors
            ERROR_COUNT=$(grep -c "ERROR" "$LOG_FILE" 2>/dev/null || echo "0")
            if [ "$ERROR_COUNT" -gt "0" ]; then
                echo "  ⚠️  Found $ERROR_COUNT errors in log"
            fi

            # Check progress
            if grep -q "Testing Configuration:" "$LOG_FILE" 2>/dev/null; then
                CONFIG=$(grep "Testing Configuration:" "$LOG_FILE" | tail -1)
                echo "  Current: $CONFIG"
            fi
        else
            echo "  Log file not created yet..."
        fi
    elif [ "$STATUS" = "PENDING" ] || [ "$STATUS" = "PD" ]; then
        REASON=$(squeue -j $JOB_ID --noheader --format="%r" 2>/dev/null)
        echo "  Reason: $REASON"
    fi

    echo ""
    sleep 10
done

echo "=" | awk '{printf "%70s\n",$0}' | tr ' ' '='
echo "Monitoring complete"

# Show test results if available
RESULTS_FILE="logs/test_results_${JOB_ID}.csv"
if [ -f "$RESULTS_FILE" ]; then
    echo ""
    echo "Test Results:"
    echo "Config (concurrent:seqs:tokens), Time(s), Throughput(turns/min)"
    cat "$RESULTS_FILE"
fi