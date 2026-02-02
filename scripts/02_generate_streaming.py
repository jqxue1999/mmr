"""
Enhanced version of generate_responses that saves results immediately as they complete.
This allows monitoring progress in real-time and prevents data loss if job fails.
"""

import argparse
import asyncio
import json
from pathlib import Path
import aiofiles
import aiohttp

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INPUT_FILE = DATA_DIR / "sampled_conversations.jsonl"

async def chat_completion(session, api_base, model, messages, temperature=0, max_tokens=2048):
    """Call vLLM OpenAI-compatible chat completion endpoint."""
    url = f"{api_base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    try:
        async with session.post(url, json=payload) as response:
            result = await response.json()
            if response.status != 200:
                return f"[ERROR] HTTP {response.status}: {result.get('error', 'Unknown error')}"
            return result["choices"][0]["message"]["content"]
    except Exception as e:
        return f"[ERROR] Exception: {str(e)}"

async def process_and_save_conversation(session, api_base, model, conv, semaphore, resp_key, file_lock, output_path, completed_counter):
    """Process a single conversation and immediately save to file."""
    async with semaphore:
        conversation_hash = conv["conversation_hash"]
        messages = conv["conversation"]

        # Build results for this conversation
        turns = []

        for i, message in enumerate(messages):
            if message["role"] == "user":
                # Build context from all messages up to and including this query
                context_messages = messages[:i+1]

                # Generate response for this turn
                response = await chat_completion(session, api_base, model, context_messages)

                turns.append({
                    "turn_idx": len(turns),
                    "user_query": message["content"],
                    resp_key: response
                })

        result = {
            "conversation_hash": conversation_hash,
            "num_turns": len(turns),
            "turns": turns
        }

        # Save immediately with file lock
        async with file_lock:
            async with aiofiles.open(output_path, mode='a') as f:
                await f.write(json.dumps(result, ensure_ascii=False) + "\n")

        # Update counter
        completed_counter['count'] += 1
        if completed_counter['count'] % 10 == 0:
            print(f"  Completed {completed_counter['count']} conversations...", flush=True)

        return conversation_hash

async def main(args):
    input_path = Path(args.input) if args.input else INPUT_FILE
    output_path = Path(args.output)
    resp_key = f"resp_{args.role}"

    # Load conversations
    with open(input_path) as f:
        conversations = [json.loads(line) for line in f]

    print(f"Loaded {len(conversations)} conversations from {input_path}")

    # Check for existing results
    existing_hashes = set()
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                try:
                    result = json.loads(line)
                    existing_hashes.add(result["conversation_hash"])
                except:
                    pass
        print(f"Found {len(existing_hashes)} already completed conversations")
    else:
        # Create empty file
        output_path.touch()

    # Filter to only unprocessed conversations
    remaining = [c for c in conversations if c["conversation_hash"] not in existing_hashes]
    print(f"Processing {len(remaining)} remaining conversations")

    if not remaining:
        print("All conversations already processed!")
        return

    # Setup async processing
    semaphore = asyncio.Semaphore(args.max_concurrent)
    file_lock = asyncio.Lock()
    completed_counter = {'count': len(existing_hashes)}

    # Custom connector with higher limits
    connector = aiohttp.TCPConnector(
        limit=args.max_concurrent * 2,
        limit_per_host=args.max_concurrent * 2
    )

    async with aiohttp.ClientSession(connector=connector) as session:
        # Process all conversations
        tasks = [
            process_and_save_conversation(
                session, args.api_base, args.model, conv,
                semaphore, resp_key, file_lock, output_path, completed_counter
            )
            for conv in remaining
        ]

        # Run all tasks
        completed_hashes = await asyncio.gather(*tasks)

    print(f"\nCompleted all {len(completed_hashes)} conversations!")
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate model responses (streaming version)")
    parser.add_argument("--api-base", required=True, help="vLLM API base URL, e.g. http://localhost:8001/v1")
    parser.add_argument("--model", required=True, help="Model name, e.g. Qwen/Qwen3-0.6B")
    parser.add_argument("--role", required=True, choices=["weak", "strong"], help="Model role: weak or strong")
    parser.add_argument("--output", required=True, help="Output file path, e.g. data/weak_responses.jsonl")
    parser.add_argument("--max-concurrent", type=int, default=64, help="Max concurrent API requests")
    parser.add_argument("--input", default=None, help="Input file (default: data/sampled_conversations.jsonl)")
    args = parser.parse_args()
    asyncio.run(main(args))