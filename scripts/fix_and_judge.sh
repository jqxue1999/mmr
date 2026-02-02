#!/bin/bash
# Script to fix errors and then run judge

echo "========================================="
echo "Fix Errors and Run Judge Pipeline"
echo "========================================="

# Step 1: Check current status
echo -e "\n📊 Checking current status..."

STRONG_COUNT=$(wc -l < /home/ji757406.ucf/mmr/data/strong_responses.jsonl 2>/dev/null || echo 0)
echo "Strong responses: $STRONG_COUNT"

# Count errors
python3 -c "
import json

strong_errors = 0
with open('/home/ji757406.ucf/mmr/data/strong_responses.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for turn in data['turns']:
            if turn.get('resp_strong', '').startswith('[ERROR]'):
                strong_errors += 1

weak_errors = 0
with open('/home/ji757406.ucf/mmr/data/weak_responses.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for turn in data['turns']:
            if turn.get('resp_weak', '').startswith('[ERROR]'):
                weak_errors += 1

print(f'Strong model errors: {strong_errors}')
print(f'Weak model errors: {weak_errors}')

if strong_errors + weak_errors > 0:
    exit(1)
"

if [ $? -eq 1 ]; then
    echo -e "\n⚠️  Errors found! Need to fix them first."

    # Create SLURM script to fix errors
    cat > /home/ji757406.ucf/mmr/scripts/fix_errors.slurm << 'EOF'
#!/bin/bash
#SBATCH --job-name=fix-errors
#SBATCH --output=/home/ji757406.ucf/mmr/logs/fix_errors_%j.log
#SBATCH --error=/home/ji757406.ucf/mmr/logs/fix_errors_%j.err
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64gb
#SBATCH --gres=gpu:b200:1
#SBATCH --time=2:00:00
#SBATCH --account=qi855292.ucf

cd /home/ji757406.ucf/mmr

# Start vLLM for strong model
echo "Starting vLLM for strong model..."
uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-30B-A3B-Instruct-2507" \
    --port 8006 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.80 \
    --max-model-len 8192 \
    --disable-log-requests &

STRONG_PID=$!

# Wait for server
echo "Waiting for server..."
for i in {1..60}; do
    if curl -s http://localhost:8006/health > /dev/null; then
        echo "Server ready!"
        break
    fi
    sleep 2
done

# Fix strong model errors
echo "Fixing strong model errors..."
uv run python scripts/retry_all_errors.py \
    --strong-api "http://localhost:8006/v1" \
    --strong-model "Qwen/Qwen3-30B-A3B-Instruct-2507" \
    --only strong

# Kill server
kill $STRONG_PID

echo "Error fixing complete!"

# Check if errors are fixed
python3 -c "
import json
errors = 0
with open('/home/ji757406.ucf/mmr/data/strong_responses.jsonl', 'r') as f:
    for line in f:
        data = json.loads(line)
        for turn in data['turns']:
            if turn.get('resp_strong', '').startswith('[ERROR]'):
                errors += 1
print(f'Remaining strong errors: {errors}')
"

# Now submit judge job
echo "Submitting judge job..."
sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm
EOF

    echo -e "\n📝 Created fix_errors.slurm script"
    echo "To fix errors and run judge:"
    echo "  sbatch scripts/fix_errors.slurm"

else
    echo -e "\n✅ No errors found! Submitting judge job directly..."
    sbatch /home/ji757406.ucf/mmr/scripts/run_judge.slurm
fi