"""
Step 0: Download the FULL WildChat-1M dataset and save to blue storage.
This downloads all conversations first, then we can sample from them later.
"""

import os
from pathlib import Path
from datasets import load_dataset

# Set cache to blue storage
CACHE_DIR = "/blue/qi855292.ucf/ji757406.ucf/datasets"
os.environ["HF_DATASETS_CACHE"] = CACHE_DIR
os.environ["HF_HOME"] = "/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

print(f"Dataset cache directory: {CACHE_DIR}")
print("=" * 60)

print("Downloading WildChat-1M dataset...")
print("This dataset contains ~1 million conversations")
print("Total size: ~7GB compressed, ~20GB uncompressed")
print("This may take 10-30 minutes depending on network speed")
print("=" * 60)

# Load the full dataset - this will cache it to blue storage
try:
    dataset = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=CACHE_DIR
    )

    print(f"\n✅ Dataset downloaded successfully!")
    print(f"Total conversations: {len(dataset):,}")

    # Show some statistics
    print("\nDataset statistics:")
    print("-" * 40)

    # Sample first few to check structure
    sample = dataset[0]
    print(f"Dataset columns: {list(sample.keys())}")

    # Count languages if available
    if "language" in sample:
        languages = {}
        for i in range(min(10000, len(dataset))):
            lang = dataset[i].get("language", "unknown")
            languages[lang] = languages.get(lang, 0) + 1

        print(f"\nTop languages (from first 10k):")
        for lang, count in sorted(languages.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"  {lang}: {count}")

    # Check conversation lengths
    if "conversation" in sample:
        turn_counts = []
        for i in range(min(10000, len(dataset))):
            conv = dataset[i]["conversation"]
            user_turns = sum(1 for msg in conv if msg.get("role") == "user")
            turn_counts.append(user_turns)

        print(f"\nConversation length distribution (first 10k):")
        print(f"  Min turns: {min(turn_counts)}")
        print(f"  Max turns: {max(turn_counts)}")
        print(f"  Avg turns: {sum(turn_counts)/len(turn_counts):.1f}")

        # Distribution
        print(f"\nTurn count distribution:")
        for i in range(1, 11):
            count = sum(1 for t in turn_counts if t == i)
            if count > 0:
                print(f"  {i} turns: {count} ({count/len(turn_counts)*100:.1f}%)")
        more = sum(1 for t in turn_counts if t > 10)
        if more > 0:
            print(f"  >10 turns: {more} ({more/len(turn_counts)*100:.1f}%)")

    print("\n" + "=" * 60)
    print(f"Dataset cached at: {CACHE_DIR}/allenai___wild_chat-1_m")
    print("You can now run the sampling script to filter conversations")

except Exception as e:
    print(f"❌ Error downloading dataset: {e}")
    print("\nTroubleshooting:")
    print("1. Check internet connection")
    print("2. Check disk space: df -h /blue/qi855292.ucf/")
    print("3. Try again - download might have been interrupted")
    raise