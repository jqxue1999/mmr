"""
Analyze with relaxed filter criteria:
1. Must be English
2. Must have at least 2 turns (not just 1)
All other criteria removed (no query length filter, no toxicity filter, no max turns)
"""

import os
from pathlib import Path
from datasets import load_dataset
from collections import defaultdict

# Use blue storage for cache
os.environ["HF_DATASETS_CACHE"] = "/blue/qi855292.ucf/ji757406.ucf/datasets"
os.environ["HF_HOME"] = "/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

def count_user_turns(conversation):
    """Count number of user messages in a conversation."""
    return sum(1 for msg in conversation if msg["role"] == "user")

def analyze_with_relaxed_filter(dataset, sample_size=None):
    """Analyze dataset with relaxed filters."""

    if sample_size is None:
        sample_size = len(dataset)

    stats = {
        "total": min(len(dataset), sample_size),
        "english": 0,
        "has_2plus_turns": 0,
        "passed_both": 0,
    }

    # Detailed breakdown
    language_dist = defaultdict(int)
    turn_dist = defaultdict(int)

    # For understanding what we'd get
    english_turn_dist = defaultdict(int)

    for i in range(stats["total"]):
        if (i + 1) % 50000 == 0:
            print(f"  Processing... {i+1:,}/{stats['total']:,}")

        example = dataset[i]

        # Check language
        lang = example.get("language", "unknown")
        language_dist[lang] += 1
        is_english = (lang == "English")
        if is_english:
            stats["english"] += 1

        # Check turn count
        conversation = example["conversation"]
        n_user_turns = count_user_turns(conversation)
        turn_dist[n_user_turns] += 1
        has_2plus_turns = (n_user_turns >= 2)
        if has_2plus_turns:
            stats["has_2plus_turns"] += 1

        # Track English conversation turn distribution
        if is_english:
            english_turn_dist[n_user_turns] += 1

        # Check if passes both
        if is_english and has_2plus_turns:
            stats["passed_both"] += 1

    return stats, language_dist, turn_dist, english_turn_dist

def main():
    print("=" * 70)
    print("WildChat-1M Analysis with RELAXED Filters")
    print("=" * 70)
    print("\n📌 Filter Criteria:")
    print("  1. Language must be English")
    print("  2. Must have at least 2 user turns")
    print("  ✅ NO query length restrictions")
    print("  ✅ NO toxicity filter")
    print("  ✅ NO maximum turn limit")
    print("-" * 70)

    print("\nLoading dataset from cache...")
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"]
    )

    total_convs = len(ds)
    print(f"Total conversations in dataset: {total_convs:,}")

    # First analyze a sample for quick results
    print(f"\n📊 Quick analysis on first 100,000 conversations...")
    print("-" * 50)

    sample_stats, lang_dist_sample, turn_dist_sample, eng_turn_dist_sample = analyze_with_relaxed_filter(ds, 100000)

    print("\n" + "=" * 70)
    print("RESULTS (100K sample)")
    print("=" * 70)

    print(f"\n✅ Passed Filters:")
    print(f"  English conversations: {sample_stats['english']:,} / {sample_stats['total']:,} ({sample_stats['english']/sample_stats['total']*100:.1f}%)")
    print(f"  Has 2+ turns: {sample_stats['has_2plus_turns']:,} / {sample_stats['total']:,} ({sample_stats['has_2plus_turns']/sample_stats['total']*100:.1f}%)")
    print(f"  → PASSED BOTH: {sample_stats['passed_both']:,} / {sample_stats['total']:,} ({sample_stats['passed_both']/sample_stats['total']*100:.1f}%)")

    print(f"\n📊 Turn Distribution (all languages):")
    for turns in range(1, 11):
        count = turn_dist_sample.get(turns, 0)
        if count > 0:
            pct = count/sample_stats['total']*100
            status = "❌ filtered" if turns < 2 else "✅ kept"
            print(f"  {turns} turn{'s' if turns > 1 else ''}: {count:,} ({pct:.1f}%) {status}")
    more = sum(c for t, c in turn_dist_sample.items() if t > 10)
    if more > 0:
        print(f"  >10 turns: {more:,} ({more/sample_stats['total']*100:.1f}%) ✅ kept")

    print(f"\n📊 Turn Distribution (English only):")
    for turns in range(1, 11):
        count = eng_turn_dist_sample.get(turns, 0)
        if count > 0:
            pct = count/sample_stats['english']*100 if sample_stats['english'] > 0 else 0
            status = "❌ filtered" if turns < 2 else "✅ kept"
            print(f"  {turns} turn{'s' if turns > 1 else ''}: {count:,} ({pct:.1f}%) {status}")
    more = sum(c for t, c in eng_turn_dist_sample.items() if t > 10)
    if more > 0:
        print(f"  >10 turns: {more:,} ({more/sample_stats['english']*100:.1f}%) ✅ kept")

    # Estimate for full dataset
    pass_rate = sample_stats['passed_both'] / sample_stats['total']
    estimated_total = int(total_convs * pass_rate)

    print("\n" + "=" * 70)
    print("FULL DATASET ESTIMATION")
    print("=" * 70)
    print(f"\n🎯 Estimated results for all {total_convs:,} conversations:")
    print(f"  Pass rate: ~{pass_rate*100:.1f}%")
    print(f"  Expected to pass filters: ~{estimated_total:,} conversations")
    print(f"  Available for sampling: ~{estimated_total:,} conversations")

    # Now let's do full scan for exact numbers
    print("\n" + "=" * 70)
    print("Do you want to scan the ENTIRE dataset for exact numbers?")
    print("This will take 2-3 minutes but give precise counts.")
    print("=" * 70)

    response = input("\nScan full dataset? (y/n): ")

    if response.lower() == 'y':
        print("\n📊 Analyzing FULL dataset...")
        print("-" * 50)

        full_stats, lang_dist_full, turn_dist_full, eng_turn_dist_full = analyze_with_relaxed_filter(ds)

        print("\n" + "=" * 70)
        print("EXACT RESULTS (Full Dataset)")
        print("=" * 70)

        print(f"\n✅ Final Numbers:")
        print(f"  Total conversations: {full_stats['total']:,}")
        print(f"  English conversations: {full_stats['english']:,} ({full_stats['english']/full_stats['total']*100:.1f}%)")
        print(f"  Has 2+ turns: {full_stats['has_2plus_turns']:,} ({full_stats['has_2plus_turns']/full_stats['total']*100:.1f}%)")
        print(f"\n  🎯 PASSED BOTH FILTERS: {full_stats['passed_both']:,} ({full_stats['passed_both']/full_stats['total']*100:.1f}%)")

        # Calculate average turns for passed conversations
        total_turns_passed = sum(turns * count for turns, count in eng_turn_dist_full.items() if turns >= 2)
        convs_passed = sum(count for turns, count in eng_turn_dist_full.items() if turns >= 2)
        avg_turns = total_turns_passed / convs_passed if convs_passed > 0 else 0

        print(f"\n📈 Statistics for conversations that passed:")
        print(f"  Total conversations: {full_stats['passed_both']:,}")
        print(f"  Total user turns: {total_turns_passed:,}")
        print(f"  Average turns per conversation: {avg_turns:.1f}")

        print(f"\n💡 Sampling Options:")
        print(f"  You have {full_stats['passed_both']:,} conversations to sample from")
        print(f"  Suggested sample sizes:")
        print(f"    - Small (testing): 500-1,000")
        print(f"    - Medium (standard): 5,000-10,000")
        print(f"    - Large (comprehensive): 20,000-50,000")
        print(f"    - Full: all {full_stats['passed_both']:,}")

if __name__ == "__main__":
    main()