"""
Flexible sampling script - sample any number of conversations from the filtered dataset.
Usage:
    uv run python scripts/01b_sample_flexible.py --sample-size 500
    uv run python scripts/01b_sample_flexible.py --sample-size 1000
    uv run python scripts/01b_sample_flexible.py --sample-size 5000
"""

import argparse
import json
import random
import os
from pathlib import Path
from datasets import load_dataset

# Use blue storage for cache
os.environ["HF_DATASETS_CACHE"] = "/blue/qi855292.ucf/ji757406.ucf/datasets"
os.environ["HF_HOME"] = "/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

FILTER_CONFIG = {
    "min_turns": 3,            # At least 3 user-assistant pairs
    "max_turns": 15,
    "language": "English",     # WildChat uses full language name
    "min_query_length": 10,
    "max_query_length": 2000,
    "seed": 42,
}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"

def count_user_turns(conversation):
    """Count number of user messages in a conversation."""
    return sum(1 for msg in conversation if msg["role"] == "user")

def filter_conversation(example):
    """Check if a conversation passes all filters."""
    if example.get("language") != FILTER_CONFIG["language"]:
        return False
    if example.get("toxic", False):
        return False

    conversation = example["conversation"]
    n_user_turns = count_user_turns(conversation)

    if n_user_turns < FILTER_CONFIG["min_turns"] or n_user_turns > FILTER_CONFIG["max_turns"]:
        return False

    # Query length filter
    for msg in conversation:
        if msg["role"] == "user":
            content_len = len(msg["content"])
            if content_len < FILTER_CONFIG["min_query_length"] or content_len > FILTER_CONFIG["max_query_length"]:
                return False

    return True

def extract_conversation(example):
    """Extract only the fields we need."""
    conversation = []
    for msg in example["conversation"]:
        conversation.append({
            "role": msg["role"],
            "content": msg["content"],
        })

    return {
        "conversation_hash": example["conversation_hash"],
        "model": example.get("model", "unknown"),
        "turn": example.get("turn", count_user_turns(example["conversation"])),
        "language": example.get("language"),
        "conversation": conversation,
    }

def main(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE = OUTPUT_DIR / f"sampled_conversations_{args.sample_size}.jsonl"

    print(f"=== Flexible Sampling from WildChat ===")
    print(f"Target sample size: {args.sample_size}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Random seed: {FILTER_CONFIG['seed']}")
    print()

    # Load dataset from cache
    print("Loading WildChat-1M from cache...")
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"]
    )
    print(f"Total conversations in dataset: {len(ds):,}")
    print()

    # Filter conversations
    print("Filtering conversations...")
    filtered = []

    for i, example in enumerate(ds):
        if (i + 1) % 100000 == 0:
            print(f"  Processed {i+1:,} / {len(ds):,} conversations, {len(filtered):,} passed filter...")

        if filter_conversation(example):
            filtered.append(extract_conversation(example))

        # Stop if we have enough
        if len(filtered) >= args.sample_size * 10:  # Get 10x to ensure good random sample
            print(f"  Collected {len(filtered):,} candidates, sufficient for sampling.")
            break

    print(f"\nFiltering complete:")
    print(f"  Total scanned: {i+1:,}")
    print(f"  Passed filter: {len(filtered):,}")
    print(f"  Pass rate: {len(filtered)/(i+1)*100:.1f}%")

    # Sample
    if len(filtered) < args.sample_size:
        print(f"\n⚠️  Warning: Only {len(filtered)} conversations passed filter, less than requested {args.sample_size}")
        print("Using all filtered conversations.")
        sampled = filtered
    else:
        random.seed(FILTER_CONFIG["seed"])
        sampled = random.sample(filtered, args.sample_size)
        print(f"\n✅ Randomly sampled {args.sample_size} conversations")

    # Calculate statistics
    total_turns = sum(c["turn"] for c in sampled)
    turn_distribution = {}
    for c in sampled:
        turns = c["turn"]
        turn_distribution[turns] = turn_distribution.get(turns, 0) + 1

    print(f"\nSample statistics:")
    print(f"  Conversations: {len(sampled)}")
    print(f"  Total user turns: {total_turns:,}")
    print(f"  Avg turns per conversation: {total_turns/len(sampled):.1f}")
    print(f"\nTurn distribution:")
    for turns in sorted(turn_distribution.keys()):
        count = turn_distribution[turns]
        print(f"  {turns} turns: {count} ({count/len(sampled)*100:.1f}%)")

    # Save
    with open(OUTPUT_FILE, "w") as f:
        for conv in sampled:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    print(f"\n✅ Saved {len(sampled)} conversations to {OUTPUT_FILE}")

    # Also save as the default file if requested
    if args.set_default:
        default_file = OUTPUT_DIR / "sampled_conversations.jsonl"
        with open(default_file, "w") as f:
            for conv in sampled:
                f.write(json.dumps(conv, ensure_ascii=False) + "\n")
        print(f"✅ Also saved as default: {default_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flexible sampling from WildChat dataset")
    parser.add_argument("--sample-size", type=int, default=500,
                        help="Number of conversations to sample (default: 500)")
    parser.add_argument("--set-default", action="store_true",
                        help="Also save as sampled_conversations.jsonl (the default file)")
    args = parser.parse_args()
    main(args)