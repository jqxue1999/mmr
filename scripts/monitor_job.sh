#!/bin/bash
# Monitor the strong model generation job

set -euo pipefail

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== MMR Strong Model Job Monitor ===${NC}"

# Function to check job status
check_job() {
    local job_id=$1
    squeue -u $USER -j $job_id --noheader --format="%i %T %r %S %M %l %D %C %m"
}

# Function to tail log file
show_log() {
    local job_id=$1
    local log_file="logs/strong_${job_id}.log"

    if [ -f "$log_file" ]; then
        echo -e "${GREEN}Recent log output:${NC}"
        tail -20 "$log_file"
    else
        echo -e "${YELLOW}Log file not found yet: $log_file${NC}"
    fi
}

# Check for running jobs
echo -e "${GREEN}Checking for running jobs...${NC}"
running_jobs=$(squeue -u $USER --name=mmr-strong --noheader --format="%i")

if [ -z "$running_jobs" ]; then
    echo -e "${YELLOW}No mmr-strong jobs currently running.${NC}"
    echo ""
    echo "To submit a new job, run:"
    echo "  sbatch scripts/run_strong.slurm"
    exit 0
fi

# Monitor each running job
for job_id in $running_jobs; do
    echo ""
    echo -e "${GREEN}Job ID: $job_id${NC}"
    echo "----------------------------------------"

    # Show job status
    job_status=$(check_job $job_id)
    if [ ! -z "$job_status" ]; then
        echo "Status: $job_status"
    fi

    echo ""
    show_log $job_id

    # Check for errors in log
    log_file="logs/strong_${job_id}.log"
    if [ -f "$log_file" ]; then
        error_count=$(grep -c "ERROR" "$log_file" 2>/dev/null || echo "0")
        if [ "$error_count" -gt 0 ]; then
            echo -e "${RED}Warning: Found $error_count ERROR messages in log${NC}"
        fi

        # Check progress
        if grep -q "Response generation finished" "$log_file" 2>/dev/null; then
            echo -e "${GREEN}Response generation completed!${NC}"

            # Check for retry attempts
            if grep -q "Found.*errors, retrying" "$log_file" 2>/dev/null; then
                echo -e "${YELLOW}Retrying errors...${NC}"
                grep "errors.*retry" "$log_file" | tail -3
            fi
        elif grep -q "vLLM server is ready" "$log_file" 2>/dev/null; then
            echo -e "${GREEN}vLLM server started, generating responses...${NC}"

            # Show progress if available
            progress=$(grep -o "\[[0-9]*/[0-9]*\]" "$log_file" | tail -1)
            if [ ! -z "$progress" ]; then
                echo "Progress: $progress"
            fi
        elif grep -q "Starting vLLM server" "$log_file" 2>/dev/null; then
            echo -e "${YELLOW}Starting vLLM server...${NC}"
        fi
    fi
done

echo ""
echo "----------------------------------------"
echo "Commands:"
echo "  Watch live:    tail -f logs/strong_<job_id>.log"
echo "  Cancel job:    scancel <job_id>"
echo "  Queue status:  squeue -u $USER"
echo "  Job info:      scontrol show job <job_id>"