"""
Sample from WildChat with minimal filtering (only remove 1-turn conversations).
Keeps all languages, all query lengths, no max turn limit.

Usage:
    uv run python scripts/01c_sample_minimal_filter.py --sample-size 5000
    uv run python scripts/01c_sample_minimal_filter.py --sample-size 10000 --language-filter English
"""

import argparse
import json
import random
import os
from pathlib import Path
from datasets import load_dataset
from collections import defaultdict

# Use blue storage for cache
os.environ["HF_DATASETS_CACHE"] = "/blue/qi855292.ucf/ji757406.ucf/datasets"
os.environ["HF_HOME"] = "/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"

def count_user_turns(conversation):
    """Count number of user messages in a conversation."""
    return sum(1 for msg in conversation if msg["role"] == "user")

def filter_conversation(example, min_turns=2, language_filter=None):
    """Check if conversation meets minimal criteria."""
    # Turn count filter (only remove 1-turn conversations)
    conversation = example["conversation"]
    n_user_turns = count_user_turns(conversation)
    if n_user_turns < min_turns:
        return False

    # Optional language filter
    if language_filter:
        if example.get("language") != language_filter:
            return False

    return True

def extract_conversation(example):
    """Extract conversation data."""
    conversation = []
    for msg in example["conversation"]:
        conversation.append({
            "role": msg["role"],
            "content": msg["content"],
        })

    return {
        "conversation_hash": example["conversation_hash"],
        "model": example.get("model", "unknown"),
        "turn": count_user_turns(example["conversation"]),
        "language": example.get("language", "unknown"),
        "conversation": conversation,
    }

def main(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create output filename based on parameters
    suffix = f"minimal_{args.sample_size}"
    if args.language_filter:
        suffix += f"_{args.language_filter.lower()}"
    OUTPUT_FILE = OUTPUT_DIR / f"sampled_conversations_{suffix}.jsonl"

    print("=" * 70)
    print("WildChat Sampling with Minimal Filter")
    print("=" * 70)
    print(f"Sample size: {args.sample_size}")
    print(f"Language filter: {args.language_filter or 'None (all languages)'}")
    print(f"Min turns: {args.min_turns}")
    print(f"Random seed: {args.seed}")
    print(f"Output: {OUTPUT_FILE}")
    print("-" * 70)

    # Load dataset
    print("\nLoading WildChat-1M from cache...")
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"]
    )
    print(f"Total conversations: {len(ds):,}")

    # Filter conversations
    print(f"\nFiltering (min {args.min_turns} turns{', ' + args.language_filter if args.language_filter else ''})...")
    filtered = []
    language_stats = defaultdict(int)
    turn_stats = defaultdict(int)

    for i, example in enumerate(ds):
        if (i + 1) % 100000 == 0:
            print(f"  Processed {i+1:,} / {len(ds):,}, found {len(filtered):,} valid...")

        if filter_conversation(example, args.min_turns, args.language_filter):
            conv_data = extract_conversation(example)
            filtered.append(conv_data)
            language_stats[conv_data["language"]] += 1
            turn_stats[conv_data["turn"]] += 1

        # Stop early if we have plenty
        if len(filtered) >= args.sample_size * 5:  # 5x for good random selection
            print(f"  Collected {len(filtered):,} valid conversations, sufficient for sampling.")
            break

    print(f"\nFiltering complete:")
    print(f"  Total processed: {i+1:,}")
    print(f"  Passed filter: {len(filtered):,} ({len(filtered)/(i+1)*100:.1f}%)")

    # Sample
    if len(filtered) < args.sample_size:
        print(f"\n⚠️  Warning: Only {len(filtered):,} conversations available, less than requested {args.sample_size}")
        sampled = filtered
    else:
        random.seed(args.seed)
        sampled = random.sample(filtered, args.sample_size)
        print(f"\n✅ Randomly sampled {args.sample_size} conversations")

    # Calculate statistics
    sampled_langs = defaultdict(int)
    sampled_turns = defaultdict(int)
    total_turns = 0

    for conv in sampled:
        sampled_langs[conv["language"]] += 1
        sampled_turns[conv["turn"]] += 1
        total_turns += conv["turn"]

    print(f"\n📊 Sample Statistics:")
    print(f"  Total conversations: {len(sampled):,}")
    print(f"  Total user turns: {total_turns:,}")
    print(f"  Average turns per conversation: {total_turns/len(sampled):.1f}")

    print(f"\n🌐 Language Distribution:")
    sorted_langs = sorted(sampled_langs.items(), key=lambda x: x[1], reverse=True)[:10]
    for lang, count in sorted_langs:
        print(f"  {lang}: {count:,} ({count/len(sampled)*100:.1f}%)")

    print(f"\n💬 Turn Distribution:")
    for turns in sorted(sampled_turns.keys())[:10]:
        count = sampled_turns[turns]
        print(f"  {turns} turns: {count:,} ({count/len(sampled)*100:.1f}%)")
    if max(sampled_turns.keys()) > 10:
        more = sum(c for t, c in sampled_turns.items() if t > 10)
        print(f"  >10 turns: {more:,} ({more/len(sampled)*100:.1f}%)")

    # Save
    with open(OUTPUT_FILE, "w") as f:
        for conv in sampled:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")
    print(f"\n✅ Saved to {OUTPUT_FILE}")

    # Optionally save as default
    if args.set_default:
        default_file = OUTPUT_DIR / "sampled_conversations.jsonl"
        with open(default_file, "w") as f:
            for conv in sampled:
                f.write(json.dumps(conv, ensure_ascii=False) + "\n")
        print(f"✅ Also saved as default: {default_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample WildChat with minimal filtering")
    parser.add_argument("--sample-size", type=int, default=5000,
                        help="Number of conversations to sample")
    parser.add_argument("--language-filter", type=str, default=None,
                        help="Optional: filter by language (e.g., 'English', 'Chinese')")
    parser.add_argument("--min-turns", type=int, default=2,
                        help="Minimum number of turns (default: 2)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--set-default", action="store_true",
                        help="Also save as sampled_conversations.jsonl")
    args = parser.parse_args()
    main(args)