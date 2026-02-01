"""
Step 2: Generate model responses for all turns in sampled conversations.

Works for both weak and strong models — just change the arguments.

Requires a vLLM server running the target model.

Example - Weak model:
  # Terminal 1: Start vLLM server
  python -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen3-0.6B --port 8001 --tensor-parallel-size 1

  # Terminal 2: Generate responses
  python scripts/02_generate_responses.py \
      --api-base http://localhost:8001/v1 \
      --model Qwen/Qwen3-0.6B \
      --role weak \
      --output data/weak_responses.jsonl

Example - Strong model:
  # Terminal 1: Start vLLM server
  python -m vllm.entrypoints.openai.api_server \
      --model Qwen/Qwen3-Next-80B-A3B-Instruct --port 8002 --tensor-parallel-size 2

  # Terminal 2: Generate responses
  python scripts/02_generate_responses.py \
      --api-base http://localhost:8002/v1 \
      --model Qwen/Qwen3-Next-80B-A3B-Instruct \
      --role strong \
      --output data/strong_responses.jsonl
"""

import argparse
import asyncio
import json
from pathlib import Path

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
        # Disable Qwen3 thinking mode to avoid wasting tokens on <think> blocks
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise RuntimeError(f"API error {resp.status}: {text[:500]}")
        result = await resp.json()
        return result["choices"][0]["message"]["content"]


async def process_conversation(session, api_base, model, conv, semaphore, resp_key):
    """Generate model responses for every user turn in a conversation."""
    conversation = conv["conversation"]
    results = []

    # Build turn-by-turn: for each user turn, provide all prior context
    messages_so_far = []
    for msg in conversation:
        if msg["role"] == "user":
            messages_so_far.append({"role": "user", "content": msg["content"]})

            # Generate response with full conversation context
            async with semaphore:
                try:
                    resp = await chat_completion(
                        session, api_base, model,
                        messages=list(messages_so_far),
                        temperature=0,
                    )
                except Exception as e:
                    resp = f"[ERROR] {e}"

            turn_idx = len(results)
            results.append({
                "turn_idx": turn_idx,
                "user_query": msg["content"],
                resp_key: resp,
            })

            # Use the ORIGINAL assistant response as context for next turn
            # (not the generated response)
        elif msg["role"] == "assistant":
            messages_so_far.append({"role": "assistant", "content": msg["content"]})

    return {
        "conversation_hash": conv["conversation_hash"],
        "num_turns": len(results),
        "turns": results,
    }


async def main(args):
    input_path = Path(args.input) if args.input else INPUT_FILE
    output_path = Path(args.output)
    resp_key = f"resp_{args.role}"  # "resp_weak" or "resp_strong"

    # Load conversations
    conversations = []
    with open(input_path) as f:
        for line in f:
            conversations.append(json.loads(line))
    print(f"Loaded {len(conversations)} conversations")
    print(f"Model: {args.model}, Role: {args.role}, Response key: {resp_key}")

    # Load existing progress for resume
    done_hashes = set()
    existing_results = []
    if output_path.exists():
        with open(output_path) as f:
            for line in f:
                obj = json.loads(line)
                done_hashes.add(obj["conversation_hash"])
                existing_results.append(obj)
        print(f"Resuming: {len(done_hashes)} conversations already done")

    remaining = [c for c in conversations if c["conversation_hash"] not in done_hashes]
    print(f"Remaining: {len(remaining)} conversations")

    if not remaining:
        print("All conversations already processed!")
        return

    semaphore = asyncio.Semaphore(args.max_concurrent)
    connector = aiohttp.TCPConnector(limit=args.max_concurrent + 10)

    async with aiohttp.ClientSession(connector=connector) as session:
        batch_size = 50
        all_results = existing_results

        for batch_start in range(0, len(remaining), batch_size):
            batch = remaining[batch_start:batch_start + batch_size]
            tasks = [
                process_conversation(session, args.api_base, args.model, conv, semaphore, resp_key)
                for conv in batch
            ]
            batch_results = await asyncio.gather(*tasks)
            all_results.extend(batch_results)

            # Save incrementally
            with open(output_path, "w") as f:
                for r in all_results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            done = batch_start + len(batch)
            total_turns = sum(r["num_turns"] for r in batch_results)
            errors = sum(
                1 for r in batch_results
                for t in r["turns"]
                if t[resp_key].startswith("[ERROR]")
            )
            print(f"  [{done}/{len(remaining)}] Batch done: {total_turns} turns, {errors} errors")

    print(f"\nDone! Saved {len(all_results)} conversations to {output_path}")
    total_turns = sum(r["num_turns"] for r in all_results)
    total_errors = sum(
        1 for r in all_results
        for t in r["turns"]
        if t[resp_key].startswith("[ERROR]")
    )
    print(f"Total turns: {total_turns}, Errors: {total_errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate model responses for sampled conversations")
    parser.add_argument("--api-base", required=True, help="vLLM server URL, e.g. http://localhost:8001/v1")
    parser.add_argument("--model", required=True, help="Model name, e.g. Qwen/Qwen3-0.6B")
    parser.add_argument("--role", required=True, choices=["weak", "strong"], help="Model role: weak or strong")
    parser.add_argument("--output", required=True, help="Output file path, e.g. data/weak_responses.jsonl")
    parser.add_argument("--max-concurrent", type=int, default=64, help="Max concurrent API requests")
    parser.add_argument("--input", default=None, help="Input file (default: data/sampled_conversations.jsonl)")
    args = parser.parse_args()
    asyncio.run(main(args))
