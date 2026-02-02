"""
Step 1: Filter and sample from WildChat dataset.
Filter: English, ≥3 user turns, query length constraints.
Sample conversations and save to data/sampled_conversations.jsonl

Note: Run 00_download_full_dataset.py first to cache the full dataset.
"""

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
    "sample_size": 500,
    "seed": 42,
}

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_FILE = OUTPUT_DIR / "sampled_conversations.jsonl"


def count_user_turns(conversation):
    """Count number of user messages in a conversation."""
    return sum(1 for msg in conversation if msg["role"] == "user")


def filter_conversation(example):
    """Check if a conversation passes all filters."""
    # Language filter
    if example.get("language") != FILTER_CONFIG["language"]:
        return False

    # Skip toxic conversations
    if example.get("toxic", False):
        return False

    conversation = example["conversation"]
    n_user_turns = count_user_turns(conversation)

    # Turn count filter
    if n_user_turns < FILTER_CONFIG["min_turns"]:
        return False
    if n_user_turns > FILTER_CONFIG["max_turns"]:
        return False

    # Query length filter: all user messages must be within bounds
    for msg in conversation:
        if msg["role"] == "user":
            content_len = len(msg["content"])
            if content_len < FILTER_CONFIG["min_query_length"]:
                return False
            if content_len > FILTER_CONFIG["max_query_length"]:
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading WildChat-1M dataset from cache...")
    print(f"Cache dir: {os.environ['HF_DATASETS_CACHE']}")

    # Load from cache (should be fast if already downloaded)
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"]
    )
    print(f"Loaded {len(ds):,} total conversations from cache")

    print("Filtering conversations...")
    print(f"Applying filters: English, {FILTER_CONFIG['min_turns']}-{FILTER_CONFIG['max_turns']} turns, "
          f"query length {FILTER_CONFIG['min_query_length']}-{FILTER_CONFIG['max_query_length']}")

    filtered = []
    total_seen = 0

    # Process all conversations (or until we have enough)
    for i, example in enumerate(ds):
        total_seen += 1
        if total_seen % 50000 == 0:
            print(f"  Processed {total_seen:,} / {len(ds):,} conversations, "
                  f"{len(filtered):,} passed filter so far...")

        if filter_conversation(example):
            filtered.append(extract_conversation(example))

        # Optional early stop if we have way more than needed
        if len(filtered) >= FILTER_CONFIG["sample_size"] * 20:
            print(f"  Collected {len(filtered):,} candidates (20x sample size), stopping.")
            break

    print(f"\nTotal conversations scanned: {total_seen:,}")
    print(f"Conversations passing filter: {len(filtered):,}")
    print(f"Filter pass rate: {len(filtered)/total_seen*100:.1f}%")

    # Sample
    random.seed(FILTER_CONFIG["seed"])
    sample_size = min(FILTER_CONFIG["sample_size"], len(filtered))
    sampled = random.sample(filtered, sample_size)

    print(f"Sampled {sample_size} conversations.")

    # Print some stats
    turn_counts = [c["turn"] for c in sampled]
    print(f"Turn count stats: min={min(turn_counts)}, max={max(turn_counts)}, "
          f"mean={sum(turn_counts)/len(turn_counts):.1f}")

    # Save
    with open(OUTPUT_FILE, "w") as f:
        for conv in sampled:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")

    print(f"Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
