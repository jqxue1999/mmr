#!/bin/bash
#SBATCH --job-name=fix-weak-conn
#SBATCH --output=logs/fix_weak_conn_%j.log
#SBATCH --error=logs/fix_weak_conn_%j.err
#SBATCH --account=qi855292.ucf
#SBATCH --partition=hpg-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=15:00

set -euo pipefail

PROJECT_DIR="/home/ji757406.ucf/mmr"
cd "$PROJECT_DIR"

# Load CUDA module
module load cuda/12.9.1

# Set up environment
export TMPDIR="/scratch/local/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

# Set up HuggingFace cache
export HF_HOME="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"
export TRANSFORMERS_CACHE="/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

echo "============================================"
echo "FIXING WEAK MODEL CONNECTION ERRORS"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "GPU:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
echo "============================================"

# First, identify which conversations have connection errors
echo "[$(date)] Identifying conversations with connection errors..."

python3 << 'EOF'
import json

# Find conversations with connection errors
error_convs = []
with open('data/weak_responses_fixed.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        conv_hash = obj['conversation_hash']
        for turn in obj['turns']:
            if turn.get('resp_weak', '').startswith('[ERROR]'):
                error_msg = turn['resp_weak'].lower()
                if 'can not write request' in error_msg or 'server disconnected' in error_msg:
                    error_convs.append(conv_hash)
                    break

# Save the list
with open('/tmp/weak_error_convs.txt', 'w') as f:
    for conv in error_convs:
        f.write(conv + '\n')

print(f"Found {len(error_convs)} conversations with connection errors")
EOF

ERROR_COUNT=$(wc -l < /tmp/weak_error_convs.txt)
echo "Will retry $ERROR_COUNT conversations"

if [ "$ERROR_COUNT" -eq 0 ]; then
    echo "No connection errors to fix!"
    exit 0
fi

# Start vLLM server with reduced concurrency for stability
echo ""
echo "[$(date)] Starting vLLM server..."

uv run python -m vllm.entrypoints.openai.api_server \
    --model "Qwen/Qwen3-0.6B" \
    --port 8011 \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.90 \
    --max-model-len 8192 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --enable-prefix-caching \
    --disable-log-requests \
    > vllm_${SLURM_JOB_ID}.log 2>&1 &

VLLM_PID=$!
echo "[$(date)] vLLM server PID: $VLLM_PID"

# Wait for server
echo "[$(date)] Waiting for vLLM server..."
SECONDS_WAITED=0
MAX_WAIT=300

while [ "$SECONDS_WAITED" -lt "$MAX_WAIT" ]; do
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "[$(date)] ERROR: vLLM server died!"
        tail -30 vllm_${SLURM_JOB_ID}.log
        exit 1
    fi

    if curl -s "http://localhost:8011/v1/models" 2>/dev/null | grep -q "Qwen3-0.6B"; then
        echo "[$(date)] Server ready after ${SECONDS_WAITED}s!"
        break
    fi

    sleep 5
    SECONDS_WAITED=$((SECONDS_WAITED + 5))
done

if [ "$SECONDS_WAITED" -ge "$MAX_WAIT" ]; then
    echo "[$(date)] ERROR: Server failed to start"
    kill "$VLLM_PID" 2>/dev/null || true
    exit 1
fi

# Retry the specific failed conversations with lower concurrency
echo ""
echo "[$(date)] Retrying failed conversations with reduced concurrency..."

python3 << 'EOF'
import json
import asyncio
import aiohttp

async def chat_completion(session, api_base, model, messages, temperature=0, max_tokens=2048):
    """Call vLLM with retry logic."""
    url = f"{api_base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    # Try up to 3 times with exponential backoff
    for attempt in range(3):
        try:
            async with session.post(url, json=payload) as response:
                result = await response.json()
                if response.status == 200:
                    return result["choices"][0]["message"]["content"]
                else:
                    print(f"  Attempt {attempt+1} failed: HTTP {response.status}")
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {str(e)[:50]}")

        if attempt < 2:
            await asyncio.sleep(2 ** attempt)  # Exponential backoff

    return f"[ERROR] Failed after 3 attempts"

async def process_conversation(session, api_base, model, conv_hash, original_conv):
    """Process a single conversation."""
    messages = original_conv["conversation"]
    turns = []

    for i, message in enumerate(messages):
        if message["role"] == "user":
            # Build context up to this turn
            context_messages = messages[:i+1]

            # Generate response
            response = await chat_completion(
                session, api_base, model, context_messages
            )

            turns.append({
                "turn_idx": len(turns),
                "user_query": message["content"],
                "resp_weak": response
            })

    return {
        "conversation_hash": conv_hash,
        "num_turns": len(turns),
        "turns": turns
    }

async def main():
    api_base = "http://localhost:8011/v1"
    model = "Qwen/Qwen3-0.6B"

    # Load error conversation hashes
    with open('/tmp/weak_error_convs.txt') as f:
        error_hashes = set(line.strip() for line in f)

    # Load original conversations
    original_convs = {}
    with open('data/sampled_conversations.jsonl') as f:
        for line in f:
            conv = json.loads(line)
            if conv["conversation_hash"] in error_hashes:
                original_convs[conv["conversation_hash"]] = conv

    print(f"Loaded {len(original_convs)} conversations to retry")

    # Load current results
    current_results = {}
    with open('data/weak_responses_fixed.jsonl') as f:
        for line in f:
            result = json.loads(line)
            current_results[result["conversation_hash"]] = result

    # Process with reduced concurrency (4 at a time)
    connector = aiohttp.TCPConnector(limit=8)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []
        for conv_hash, conv in original_convs.items():
            task = process_conversation(
                session, api_base, model, conv_hash, conv
            )
            tasks.append(task)

        print(f"Processing {len(tasks)} conversations with concurrency=4...")

        # Process in batches of 4
        for i in range(0, len(tasks), 4):
            batch = tasks[i:i+4]
            batch_results = await asyncio.gather(*batch)

            # Update current results
            for result in batch_results:
                current_results[result["conversation_hash"]] = result

                # Count errors
                errors = sum(1 for turn in result["turns"]
                           if turn.get("resp_weak", "").startswith("[ERROR]"))
                if errors == 0:
                    print(f"  ✓ Fixed: {result['conversation_hash'][:10]}...")
                else:
                    print(f"  ✗ Still has {errors} errors: {result['conversation_hash'][:10]}...")

    # Write all results back
    with open('data/weak_responses_retry.jsonl', 'w') as f:
        # Write in same order as original file
        with open('data/weak_responses_fixed.jsonl') as orig:
            for line in orig:
                old_result = json.loads(line)
                conv_hash = old_result["conversation_hash"]
                if conv_hash in current_results:
                    json.dump(current_results[conv_hash], f, ensure_ascii=False)
                    f.write('\n')

# Run the async function
asyncio.run(main())
EOF

# Check final results
echo ""
echo "============================================"
echo "RESULTS"
echo "============================================"

INITIAL_ERRORS=$(python3 -c "
import json
count = 0
with open('data/weak_responses_fixed.jsonl') as f:
    for line in f:
        obj = json.loads(line)
        for t in obj.get('turns', []):
            if t.get('resp_weak', '').startswith('[ERROR]'):
                count += 1
print(count)
")

FINAL_ERRORS=$(python3 -c "
import json
count = 0
try:
    with open('data/weak_responses_retry.jsonl') as f:
        for line in f:
            obj = json.loads(line)
            for t in obj.get('turns', []):
                if t.get('resp_weak', '').startswith('[ERROR]'):
                    count += 1
except:
    count = -1
print(count)
")

echo "Initial errors: $INITIAL_ERRORS"
echo "Final errors: $FINAL_ERRORS"

if [ "$FINAL_ERRORS" -ge 0 ] && [ "$FINAL_ERRORS" -lt "$INITIAL_ERRORS" ]; then
    FIXED=$((INITIAL_ERRORS - FINAL_ERRORS))
    echo "Successfully fixed: $FIXED errors"

    # Replace the file
    cp data/weak_responses_fixed.jsonl data/weak_responses_before_retry.jsonl
    cp data/weak_responses_retry.jsonl data/weak_responses_fixed.jsonl
    echo "✅ Updated weak_responses_fixed.jsonl"
else
    echo "❌ No improvement or error"
fi

# Cleanup
kill "$VLLM_PID" 2>/dev/null || true
rm -rf "$TMPDIR" 2>/dev/null || true
rm -f /tmp/weak_error_convs.txt

echo "[$(date)] Done!"