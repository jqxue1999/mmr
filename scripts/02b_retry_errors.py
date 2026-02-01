"""
Retry failed turns (those with [ERROR] prefix) in a responses file.
"""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp


async def chat_completion(session, api_base, model, messages, temperature=0, max_tokens=2048):
    url = f"{api_base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise RuntimeError(f"API error {resp.status}: {text[:500]}")
        result = await resp.json()
        return result["choices"][0]["message"]["content"]


async def main(args):
    resp_key = f"resp_{args.role}"
    file_path = Path(args.file)

    # Load all results
    results = []
    with open(file_path) as f:
        for line in f:
            results.append(json.loads(line))

    # Also load original conversations to rebuild context
    data_dir = file_path.parent
    convs = {}
    with open(data_dir / "sampled_conversations.jsonl") as f:
        for line in f:
            c = json.loads(line)
            convs[c["conversation_hash"]] = c

    # Find errors
    error_tasks = []
    for conv_result in results:
        conv_hash = conv_result["conversation_hash"]
        for turn in conv_result["turns"]:
            if turn[resp_key].startswith("[ERROR]"):
                error_tasks.append((conv_result, turn, conv_hash))

    print(f"Found {len(error_tasks)} failed turns to retry")
    if not error_tasks:
        return

    semaphore = asyncio.Semaphore(4)
    connector = aiohttp.TCPConnector(limit=8)
    fixed = 0

    async with aiohttp.ClientSession(connector=connector) as session:
        for conv_result, turn, conv_hash in error_tasks:
            orig_conv = convs[conv_hash]["conversation"]
            # Rebuild messages up to this turn
            messages = []
            user_count = 0
            for msg in orig_conv:
                if msg["role"] == "user":
                    if user_count == turn["turn_idx"]:
                        messages.append({"role": "user", "content": msg["content"]})
                        break
                    messages.append({"role": "user", "content": msg["content"]})
                    user_count += 1
                elif msg["role"] == "assistant":
                    messages.append({"role": "assistant", "content": msg["content"]})

            async with semaphore:
                try:
                    resp = await chat_completion(
                        session, args.api_base, args.model, messages, temperature=0
                    )
                    turn[resp_key] = resp
                    fixed += 1
                except Exception as e:
                    print(f"  Still failed: {e}")

    # Save
    with open(file_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    remaining_errors = sum(
        1 for r in results for t in r["turns"] if t[resp_key].startswith("[ERROR]")
    )
    print(f"Fixed {fixed} turns. Remaining errors: {remaining_errors}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--role", required=True, choices=["weak", "strong"])
    parser.add_argument("--file", required=True, help="The responses jsonl file to fix")
    args = parser.parse_args()
    asyncio.run(main(args))
