"""
Analyze the actual context lengths in our dataset to optimize MAX_MODEL_LEN setting.
"""

import json
from pathlib import Path
from collections import defaultdict
import tiktoken

# Approximate tokenizer (using GPT-2 tokenizer as proxy for estimation)
# Qwen models typically have similar token ratios
enc = tiktoken.get_encoding("cl100k_base")

def estimate_tokens(text):
    """Estimate token count for a text."""
    try:
        return len(enc.encode(text))
    except:
        # Fallback: rough estimate of 1 token per 4 characters
        return len(text) // 4

def analyze_conversations(file_path):
    """Analyze context lengths in conversations."""

    context_lengths = []
    turn_lengths = defaultdict(list)
    max_context_per_turn = defaultdict(int)

    with open(file_path) as f:
        for line_num, line in enumerate(f):
            if line_num >= 100:  # Analyze first 100 conversations for speed
                break

            conv = json.loads(line)
            conversation = conv["conversation"]

            # Build context progressively for each turn
            context = ""
            turn_num = 0

            for msg in conversation:
                if msg["role"] == "user":
                    # Current context length before this query
                    context_tokens = estimate_tokens(context)
                    query_tokens = estimate_tokens(msg["content"])
                    total_tokens = context_tokens + query_tokens

                    context_lengths.append(total_tokens)
                    turn_lengths[turn_num].append(total_tokens)
                    max_context_per_turn[turn_num] = max(max_context_per_turn[turn_num], total_tokens)

                    # Add to context
                    context += f"User: {msg['content']}\n"
                    turn_num += 1

                elif msg["role"] == "assistant":
                    # Add assistant response to context for next turn
                    context += f"Assistant: {msg['content']}\n"

    return context_lengths, turn_lengths, max_context_per_turn

def main():
    print("=" * 70)
    print("Context Length Analysis for Conversations")
    print("=" * 70)

    data_file = Path("data/sampled_conversations.jsonl")

    if not data_file.exists():
        print(f"Error: {data_file} not found!")
        return

    print(f"Analyzing: {data_file}")
    print("Analyzing first 100 conversations for context length patterns...")
    print("-" * 70)

    context_lengths, turn_lengths, max_per_turn = analyze_conversations(data_file)

    # Calculate statistics
    if context_lengths:
        sorted_lengths = sorted(context_lengths)

        print("\n📊 Overall Context Length Statistics (in tokens):")
        print(f"  Min: {min(context_lengths)}")
        print(f"  Max: {max(context_lengths)}")
        print(f"  Average: {sum(context_lengths) / len(context_lengths):.0f}")
        print(f"  Median: {sorted_lengths[len(sorted_lengths)//2]}")

        # Percentiles
        print("\n📈 Percentiles:")
        percentiles = [50, 75, 90, 95, 99]
        for p in percentiles:
            idx = int(len(sorted_lengths) * p / 100)
            print(f"  {p}th percentile: {sorted_lengths[min(idx, len(sorted_lengths)-1)]} tokens")

        # Distribution
        print("\n📊 Distribution:")
        ranges = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, float('inf'))]
        for low, high in ranges:
            count = sum(1 for x in context_lengths if low <= x < high)
            pct = count / len(context_lengths) * 100
            label = f"{low}-{high}" if high != float('inf') else f">{low}"
            print(f"  {label:>10} tokens: {count:4} ({pct:5.1f}%)")

        # Per-turn analysis
        print("\n💬 Context Length by Turn Number:")
        for turn in sorted(max_per_turn.keys())[:10]:
            if turn_lengths[turn]:
                avg = sum(turn_lengths[turn]) / len(turn_lengths[turn])
                max_val = max_per_turn[turn]
                print(f"  Turn {turn}: avg={avg:.0f}, max={max_val}")

        # Recommendations
        print("\n" + "=" * 70)
        print("🎯 RECOMMENDATIONS")
        print("=" * 70)

        p95 = sorted_lengths[int(len(sorted_lengths) * 0.95)]
        p99 = sorted_lengths[int(len(sorted_lengths) * 0.99)]

        print(f"\n1. For 95% coverage: MAX_MODEL_LEN = {min(4096, ((p95 // 512) + 1) * 512)}")
        print(f"   - Covers 95% of conversations")
        print(f"   - Good balance of speed and coverage")

        print(f"\n2. For 99% coverage: MAX_MODEL_LEN = {min(8192, ((p99 // 512) + 1) * 512)}")
        print(f"   - Covers 99% of conversations")
        print(f"   - Slightly slower but more complete")

        print(f"\n3. Current setting: MAX_MODEL_LEN = 32768")
        print(f"   - Massive overkill for this dataset!")
        print(f"   - Wastes memory and slows processing")

        # For our data
        if p95 < 2048:
            print("\n✅ Recommended setting: MAX_MODEL_LEN = 2048")
            print("   This will handle most conversations efficiently")
        elif p95 < 4096:
            print("\n✅ Recommended setting: MAX_MODEL_LEN = 4096")
            print("   Good balance for your data")
        else:
            print(f"\n✅ Recommended setting: MAX_MODEL_LEN = {min(8192, ((p95 // 1024) + 1) * 1024)}")

if __name__ == "__main__":
    main()