#!/bin/bash
# Complete pipeline: monitor -> fix errors -> judge

echo "========================================="
echo "MMR Auto Pipeline"
echo "========================================="

# Step 1: Monitor until generation completes
while true; do
    echo -e "\n[$(date '+%H:%M:%S')] Checking generation progress..."

    # Count completed
    if [ -f /home/ji757406.ucf/mmr/data/strong_responses.jsonl ]; then
        COMPLETED=$(wc -l < /home/ji757406.ucf/mmr/data/strong_responses.jsonl)
    else
        COMPLETED=0
    fi

    echo "  Completed: $COMPLETED/2000 ($((COMPLETED*100/2000))%)"

    # Check if complete or nearly complete
    if [ $COMPLETED -ge 2000 ] || [ $COMPLETED -ge 1950 ]; then
        echo "✅ Generation complete enough! ($COMPLETED conversations)"

        # Check if job still running
        if squeue -u ji757406.ucf | grep -q "strong-30b"; then
            echo "  Waiting for job to finish writing..."
            sleep 30
        fi

        # Backup to blue
        echo -e "\n📦 Backing up to blue storage..."
        TIMESTAMP=$(date +%Y%m%d_%H%M)
        cp /home/ji757406.ucf/mmr/data/strong_responses.jsonl \
           "/blue/qi855292.ucf/ji757406.ucf/mmr_results/strong_responses_30b_${COMPLETED}_${TIMESTAMP}.jsonl"
        echo "  Backed up!"

        break
    fi

    # Check if job still running
    if ! squeue -u ji757406.ucf | grep -q "strong-30b"; then
        echo "⚠️  Job no longer running at $COMPLETED conversations"
        if [ $COMPLETED -ge 1900 ]; then
            echo "  Close enough, proceeding..."
            break
        else
            echo "  Job ended prematurely. Check logs."
            exit 1
        fi
    fi

    # Wait 10 minutes
    echo "  Next check in 10 minutes..."
    sleep 600
done

# Step 2: Check for errors
echo -e "\n========================================="
echo "Checking for errors in responses..."
echo "========================================="

python3 -c "
import json

# Check strong responses
strong_errors = 0
with open('/home/ji757406.ucf/mmr/data/strong_responses.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for turn in data['turns']:
            if turn.get('resp_strong', '').startswith('[ERROR]'):
                strong_errors += 1

# Check weak responses
weak_errors = 0
with open('/home/ji757406.ucf/mmr/data/weak_responses.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for turn in data['turns']:
            if turn.get('resp_weak', '').startswith('[ERROR]'):
                weak_errors += 1

print(f'Strong model errors: {strong_errors}')
print(f'Weak model errors: {weak_errors}')
print(f'Total errors to fix: {strong_errors + weak_errors}')

# Save error counts
import sys
sys.exit(strong_errors + weak_errors)
"

ERROR_COUNT=$?

if [ $ERROR_COUNT -gt 0 ]; then
    echo -e "\n🔧 Found $ERROR_COUNT errors. Need to fix them first!"
    echo "Please run error retry script before judging:"
    echo "  1. Start vLLM servers for both models"
    echo "  2. Run: uv run python scripts/retry_all_errors.py"
    echo "  3. Then submit judge job"

    # Create a reminder script
    cat > /home/ji757406.ucf/mmr/run_judge_after_fix.sh << 'EOF'
#!/bin/bash
echo "Submitting judge job..."
sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm
EOF
    chmod +x /home/ji757406.ucf/mmr/run_judge_after_fix.sh

    echo -e "\nAfter fixing errors, run: ./run_judge_after_fix.sh"
else
    echo -e "\n✅ No errors found! Proceeding to judge..."

    # Step 3: Submit judge job
    echo -e "\n========================================="
    echo "Submitting judge job..."
    echo "========================================="

    JOB_ID=$(sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm | awk '{print $4}')

    if [ -n "$JOB_ID" ]; then
        echo "✅ Judge job submitted! Job ID: $JOB_ID"
        echo ""
        echo "📋 Next steps:"
        echo "  1. Monitor: squeue -j $JOB_ID"
        echo "  2. Logs: tail -f /home/ji757406.ucf/mmr/logs/judge_${JOB_ID}.log"
        echo "  3. After completion: uv run python scripts/04_analyze_difficulty.py"
    else
        echo "❌ Failed to submit judge job"
    fi
fi

echo -e "\n========================================="
echo "Pipeline check complete at $(date)"
echo "========================================="