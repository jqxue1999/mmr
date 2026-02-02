#!/bin/bash
# Auto monitor and proceed script

while true; do
    echo "========================================="
    echo "Checking at $(date)"

    # Count completed
    COMPLETED=$(wc -l < /home/ji757406.ucf/mmr/data/strong_responses.jsonl)
    echo "Completed: $COMPLETED/2000"

    # Check if complete
    if [ $COMPLETED -ge 2000 ]; then
        echo "✅ Generation complete!"

        # Backup to blue
        echo "Backing up to blue storage..."
        cp /home/ji757406.ucf/mmr/data/strong_responses.jsonl \
           /blue/qi855292.ucf/ji757406.ucf/mmr_results/strong_responses_30b_final.jsonl

        # Submit judge job
        echo "Submitting judge job..."
        sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm

        echo "Done! Judge job submitted."
        break
    fi

    # Check if job still running
    if ! squeue -u ji757406.ucf | grep -q "strong-30b"; then
        echo "⚠️ Job no longer running. Completed: $COMPLETED"
        if [ $COMPLETED -ge 1900 ]; then
            echo "Close enough, proceeding..."
            sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm
            break
        else
            echo "Job ended prematurely."
            break
        fi
    fi

    # Wait 10 minutes
    echo "Next check in 10 minutes..."
    sleep 600
done