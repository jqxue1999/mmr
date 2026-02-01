"""
Step 1: Download and filter WildChat dataset.
Filter: English, ≥3 user turns, query length constraints.
Sample 500 conversations and save to data/sampled_conversations.jsonl
"""

import json
import random
from pathlib import Path
from datasets import load_dataset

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

    print("Loading WildChat-1M dataset (streaming)...")
    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)

    print("Filtering conversations...")
    filtered = []
    total_seen = 0

    for example in ds:
        total_seen += 1
        if total_seen % 50000 == 0:
            print(f"  Processed {total_seen} conversations, {len(filtered)} passed filter so far...")

        if filter_conversation(example):
            filtered.append(extract_conversation(example))

        # Early stop: once we have enough candidates (10x sample size), stop
        if len(filtered) >= FILTER_CONFIG["sample_size"] * 10:
            print(f"  Collected {len(filtered)} candidates, stopping early.")
            break

    print(f"\nTotal conversations scanned: {total_seen}")
    print(f"Conversations passing filter: {len(filtered)}")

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
