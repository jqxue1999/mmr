"""
Handle long context errors by retrying with adjusted parameters.
For turns that failed due to context length, retry with:
1. Smaller max_tokens
2. Or use a separate server with larger context window
"""

import argparse
import asyncio
import json
from pathlib import Path
import aiohttp

async def chat_completion_adaptive(session, api_base, model, messages, temperature=0):
    """Try different max_tokens settings for long contexts."""
    url = f"{api_base}/chat/completions"

    # Calculate approximate input tokens (rough estimate)
    input_text = " ".join([m["content"] for m in messages])
    estimated_input_tokens = len(input_text) // 4  # rough estimate

    # Try different max_tokens based on input size
    max_tokens_options = []
    if estimated_input_tokens < 6000:
        max_tokens_options = [2048, 1536, 1024]
    elif estimated_input_tokens < 7000:
        max_tokens_options = [1024, 768, 512]
    else:
        max_tokens_options = [512, 256, 128]  # Very long context, limit output

    for max_tokens in max_tokens_options:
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
                if response.status == 200:
                    return result["choices"][0]["message"]["content"]
                elif "context length" in str(result.get('error', '')):
                    # Context too long, try smaller max_tokens
                    continue
                else:
                    return f"[ERROR] HTTP {response.status}: {result.get('error', 'Unknown error')}"
        except Exception as e:
            return f"[ERROR] Exception: {str(e)}"

    return "[ERROR] Could not process even with minimal max_tokens"

async def process_error_turn(session, api_base, model, conversation, turn_idx, resp_key, semaphore):
    """Process a single error turn."""
    async with semaphore:
        messages = conversation["conversation"]

        # Find the specific turn
        user_turn_count = 0
        for i, message in enumerate(messages):
            if message["role"] == "user":
                if user_turn_count == turn_idx:
                    # Build context up to this turn
                    context_messages = messages[:i+1]

                    # Try adaptive completion
                    response = await chat_completion_adaptive(
                        session, api_base, model, context_messages
                    )

                    return turn_idx, response
                user_turn_count += 1

        return turn_idx, "[ERROR] Turn not found"

async def main(args):
    input_path = Path(args.input)
    output_path = Path(args.output)
    resp_key = f"resp_{args.role}"

    # Load results and find errors
    conversations_with_errors = {}
    error_count = 0

    with open(input_path) as f:
        for line_num, line in enumerate(f):
            result = json.loads(line)
            conv_hash = result["conversation_hash"]

            error_turns = []
            for turn in result["turns"]:
                if turn.get(resp_key, "").startswith("[ERROR]") and "context length" in turn[resp_key]:
                    error_turns.append(turn["turn_idx"])
                    error_count += 1

            if error_turns:
                conversations_with_errors[conv_hash] = {
                    "line_num": line_num,
                    "result": result,
                    "error_turns": error_turns
                }

    print(f"Found {error_count} context length errors in {len(conversations_with_errors)} conversations")

    if not conversations_with_errors:
        print("No context length errors to fix!")
        return

    # Load original conversations
    original_convs = {}
    with open(Path(args.original)) as f:
        for line in f:
            conv = json.loads(line)
            original_convs[conv["conversation_hash"]] = conv

    # Process errors
    semaphore = asyncio.Semaphore(args.max_concurrent)
    connector = aiohttp.TCPConnector(
        limit=args.max_concurrent * 2,
        limit_per_host=args.max_concurrent * 2
    )

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = []

        for conv_hash, error_info in conversations_with_errors.items():
            if conv_hash not in original_convs:
                print(f"Warning: conversation {conv_hash} not found in original data")
                continue

            original_conv = original_convs[conv_hash]

            for turn_idx in error_info["error_turns"]:
                task = process_error_turn(
                    session, args.api_base, args.model,
                    original_conv, turn_idx, resp_key, semaphore
                )
                tasks.append((conv_hash, task))

        print(f"Processing {len(tasks)} error turns...")

        # Run all tasks
        results = []
        for conv_hash, task in tasks:
            turn_idx, new_response = await task
            results.append((conv_hash, turn_idx, new_response))

            if not new_response.startswith("[ERROR]"):
                print(f"  Fixed: {conv_hash[:10]}... turn {turn_idx}")
            else:
                print(f"  Still failed: {conv_hash[:10]}... turn {turn_idx}")

    # Update results
    fixed_count = 0
    still_error = 0

    # Read all lines
    all_lines = []
    with open(input_path) as f:
        all_lines = f.readlines()

    # Apply fixes
    for conv_hash, turn_idx, new_response in results:
        if conv_hash in conversations_with_errors:
            line_num = conversations_with_errors[conv_hash]["line_num"]
            result = json.loads(all_lines[line_num])

            # Update the specific turn
            for turn in result["turns"]:
                if turn["turn_idx"] == turn_idx:
                    turn[resp_key] = new_response
                    if not new_response.startswith("[ERROR]"):
                        fixed_count += 1
                    else:
                        still_error += 1
                    break

            # Update the line
            all_lines[line_num] = json.dumps(result, ensure_ascii=False) + "\n"

    # Write updated results
    with open(output_path, "w") as f:
        f.writelines(all_lines)

    print(f"\n✅ Fixed {fixed_count} errors")
    print(f"❌ Still have {still_error} errors (need even larger context)")
    print(f"💾 Results saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Handle long context errors")
    parser.add_argument("--input", required=True, help="Input file with errors")
    parser.add_argument("--output", required=True, help="Output file (fixed)")
    parser.add_argument("--original", default="data/sampled_conversations.jsonl",
                       help="Original conversations file")
    parser.add_argument("--api-base", required=True, help="vLLM API base URL")
    parser.add_argument("--model", required=True, help="Model name")
    parser.add_argument("--role", required=True, choices=["weak", "strong"])
    parser.add_argument("--max-concurrent", type=int, default=8,
                       help="Max concurrent requests (lower for long contexts)")

    args = parser.parse_args()
    asyncio.run(main(args))