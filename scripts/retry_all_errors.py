#!/usr/bin/env python3
"""
Retry all errors in both weak and strong responses before running judge
"""

import json
import asyncio
import aiohttp
from pathlib import Path
import argparse
from typing import List, Dict

async def get_completion(session, api_base, model, messages, temperature=0.7):
    """Call model API."""
    url = f"{api_base}/chat/completions"

    # Adjust max_tokens based on model
    if "0.6B" in model or "0-6B" in model:
        max_tokens = 1024
    else:
        max_tokens = 2048

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    try:
        async with session.post(url, json=payload, timeout=60) as response:
            result = await response.json()
            if response.status == 200:
                return result["choices"][0]["message"]["content"]
            else:
                print(f"Error {response.status}: {result}")
                return f"[ERROR] HTTP {response.status}: {result.get('message', 'Unknown error')}"
    except asyncio.TimeoutError:
        return "[ERROR] Request timeout"
    except Exception as e:
        return f"[ERROR] {str(e)}"

async def retry_errors(api_base: str, model: str, role: str):
    """Retry all errors for a specific model."""

    # Determine file paths
    if role == "weak":
        response_file = "data/weak_responses.jsonl"
        resp_key = "resp_weak"
    else:
        response_file = "data/strong_responses.jsonl"
        resp_key = "resp_strong"

    # Load conversations
    conversations = {}
    with open("data/sampled_conversations.jsonl") as f:
        for line in f:
            conv = json.loads(line)
            conversations[conv["conversation_hash"]] = conv["conversation"]

    # Find errors
    errors_to_retry = []
    all_results = []

    with open(response_file) as f:
        for line in f:
            result = json.loads(line)
            all_results.append(result)
            conv_hash = result["conversation_hash"]

            for turn in result["turns"]:
                if turn.get(resp_key, "").startswith("[ERROR]"):
                    errors_to_retry.append({
                        "conv_hash": conv_hash,
                        "turn_idx": turn["turn_idx"],
                        "result_idx": len(all_results) - 1,
                        "turn_in_results": turn
                    })

    print(f"Found {len(errors_to_retry)} errors to retry for {role} model")

    if not errors_to_retry:
        return

    # Retry errors
    async with aiohttp.ClientSession() as session:
        for i, error_item in enumerate(errors_to_retry):
            conv_hash = error_item["conv_hash"]
            turn_idx = error_item["turn_idx"]

            if conv_hash not in conversations:
                print(f"Warning: conversation {conv_hash} not found")
                continue

            conversation = conversations[conv_hash]

            # Build context up to this turn
            context_messages = []
            user_turn_count = 0

            for msg in conversation:
                if msg["role"] == "user":
                    if user_turn_count == turn_idx:
                        # This is the current query
                        current_query = msg["content"]
                        context_messages.append({"role": "user", "content": current_query})
                        break
                    user_turn_count += 1
                    context_messages.append({"role": msg["role"], "content": msg["content"]})
                else:
                    # Include assistant responses before current turn
                    if user_turn_count <= turn_idx:
                        context_messages.append({"role": msg["role"], "content": msg["content"]})

            print(f"Retrying {i+1}/{len(errors_to_retry)}: conv {conv_hash[:10]}..., turn {turn_idx}")

            # Get new response
            new_response = await get_completion(session, api_base, model, context_messages)

            if not new_response.startswith("[ERROR]"):
                # Update the result
                error_item["turn_in_results"][resp_key] = new_response
                print(f"  ✅ Success!")
            else:
                print(f"  ❌ Still failed: {new_response[:100]}")

    # Save updated results
    output_file = response_file.replace(".jsonl", "_fixed.jsonl")
    with open(output_file, "w") as f:
        for result in all_results:
            json.dump(result, f, ensure_ascii=False)
            f.write("\n")

    print(f"Saved fixed results to {output_file}")

    # Count remaining errors
    remaining_errors = 0
    for result in all_results:
        for turn in result["turns"]:
            if turn.get(resp_key, "").startswith("[ERROR]"):
                remaining_errors += 1

    print(f"Remaining errors: {remaining_errors}")

    # Replace original file if all errors fixed or significantly reduced
    if remaining_errors == 0:
        import shutil
        shutil.move(output_file, response_file)
        print(f"All errors fixed! Replaced {response_file}")
    elif remaining_errors < len(errors_to_retry) / 2:
        import shutil
        shutil.copy(response_file, response_file.replace(".jsonl", "_backup.jsonl"))
        shutil.move(output_file, response_file)
        print(f"Errors reduced from {len(errors_to_retry)} to {remaining_errors}. Replaced {response_file}")

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weak-api", default="http://localhost:8005/v1", help="Weak model API")
    parser.add_argument("--weak-model", default="Qwen/Qwen3-0.6B", help="Weak model name")
    parser.add_argument("--strong-api", default="http://localhost:8006/v1", help="Strong model API")
    parser.add_argument("--strong-model", default="Qwen/Qwen3-30B-A3B-Instruct-2507", help="Strong model name")
    parser.add_argument("--only", choices=["weak", "strong"], help="Only retry specific model")
    args = parser.parse_args()

    if args.only != "strong":
        print("\n=== Retrying weak model errors ===")
        await retry_errors(args.weak_api, args.weak_model, "weak")

    if args.only != "weak":
        print("\n=== Retrying strong model errors ===")
        await retry_errors(args.strong_api, args.strong_model, "strong")

    print("\n✅ Error retry complete!")

if __name__ == "__main__":
    asyncio.run(main())