"""
Analyze the impact of each filter criterion on the WildChat dataset.
Shows what percentage of conversations are filtered out by each condition.
"""

import os
from pathlib import Path
from datasets import load_dataset
from collections import defaultdict

# Use blue storage for cache
os.environ["HF_DATASETS_CACHE"] = "/blue/qi855292.ucf/ji757406.ucf/datasets"
os.environ["HF_HOME"] = "/blue/qi855292.ucf/ji757406.ucf/huggingface_cache"

FILTER_CONFIG = {
    "min_turns": 3,            # At least 3 user-assistant pairs
    "max_turns": 15,
    "language": "English",     # WildChat uses full language name
    "min_query_length": 10,
    "max_query_length": 2000,
}

def count_user_turns(conversation):
    """Count number of user messages in a conversation."""
    return sum(1 for msg in conversation if msg["role"] == "user")

def analyze_dataset(dataset, sample_size=100000):
    """Analyze filter impact on dataset."""

    # Statistics counters
    stats = defaultdict(int)
    stats["total"] = min(len(dataset), sample_size)

    # Detailed breakdown
    language_dist = defaultdict(int)
    turn_dist = defaultdict(int)
    toxic_count = 0

    # Track which filters each conversation fails
    filter_failures = defaultdict(list)

    # Process conversations
    for i in range(stats["total"]):
        if (i + 1) % 10000 == 0:
            print(f"  Analyzing... {i+1:,}/{stats['total']:,}")

        example = dataset[i]
        conv_id = i
        passed_all = True

        # Language filter
        lang = example.get("language", "unknown")
        language_dist[lang] += 1
        if lang != FILTER_CONFIG["language"]:
            stats["failed_language"] += 1
            filter_failures[conv_id].append("language")
            passed_all = False

        # Toxic filter
        if example.get("toxic", False):
            stats["failed_toxic"] += 1
            toxic_count += 1
            filter_failures[conv_id].append("toxic")
            passed_all = False

        # Turn count filter
        conversation = example["conversation"]
        n_user_turns = count_user_turns(conversation)
        turn_dist[n_user_turns] += 1

        if n_user_turns < FILTER_CONFIG["min_turns"]:
            stats["failed_too_few_turns"] += 1
            filter_failures[conv_id].append("too_few_turns")
            passed_all = False
        elif n_user_turns > FILTER_CONFIG["max_turns"]:
            stats["failed_too_many_turns"] += 1
            filter_failures[conv_id].append("too_many_turns")
            passed_all = False

        # Query length filter
        failed_query_length = False
        query_too_short = 0
        query_too_long = 0

        for msg in conversation:
            if msg["role"] == "user":
                content_len = len(msg.get("content", ""))
                if content_len < FILTER_CONFIG["min_query_length"]:
                    query_too_short += 1
                    failed_query_length = True
                elif content_len > FILTER_CONFIG["max_query_length"]:
                    query_too_long += 1
                    failed_query_length = True

        if failed_query_length:
            if query_too_short > 0:
                stats["failed_query_too_short"] += 1
                filter_failures[conv_id].append("query_too_short")
            if query_too_long > 0:
                stats["failed_query_too_long"] += 1
                filter_failures[conv_id].append("query_too_long")
            passed_all = False

        # Track if passed all filters
        if passed_all:
            stats["passed_all"] += 1

    # Calculate combinations of failures
    single_failure = 0
    multiple_failures = 0
    failure_combinations = defaultdict(int)

    for conv_id, failures in filter_failures.items():
        if len(failures) == 1:
            single_failure += 1
        else:
            multiple_failures += 1

        # Track common combinations
        failure_key = "+".join(sorted(failures))
        failure_combinations[failure_key] += 1

    return stats, language_dist, turn_dist, toxic_count, failure_combinations

def main():
    print("=" * 70)
    print("WildChat-1M Filter Impact Analysis")
    print("=" * 70)

    print("\nLoading dataset from cache...")
    ds = load_dataset(
        "allenai/WildChat-1M",
        split="train",
        cache_dir=os.environ["HF_DATASETS_CACHE"]
    )

    total_convs = len(ds)
    print(f"Total conversations in dataset: {total_convs:,}")

    # Analyze a representative sample
    sample_size = min(100000, total_convs)  # Analyze first 100k for speed
    print(f"\nAnalyzing first {sample_size:,} conversations...")
    print("-" * 50)

    stats, lang_dist, turn_dist, toxic_count, failure_combos = analyze_dataset(ds, sample_size)

    # Print results
    print("\n" + "=" * 70)
    print("FILTER IMPACT RESULTS")
    print("=" * 70)

    print(f"\n📊 Overall Statistics:")
    print(f"  Total analyzed: {stats['total']:,}")
    print(f"  Passed all filters: {stats['passed_all']:,} ({stats['passed_all']/stats['total']*100:.1f}%)")
    print(f"  Failed at least one: {stats['total'] - stats['passed_all']:,} ({(stats['total'] - stats['passed_all'])/stats['total']*100:.1f}%)")

    print(f"\n🌐 Language Distribution:")
    print(f"  English: {lang_dist.get('English', 0):,} ({lang_dist.get('English', 0)/stats['total']*100:.1f}%)")
    print(f"  Chinese: {lang_dist.get('Chinese', 0):,} ({lang_dist.get('Chinese', 0)/stats['total']*100:.1f}%)")
    print(f"  Russian: {lang_dist.get('Russian', 0):,} ({lang_dist.get('Russian', 0)/stats['total']*100:.1f}%)")
    other_langs = sum(count for lang, count in lang_dist.items() if lang not in ['English', 'Chinese', 'Russian'])
    print(f"  Other languages: {other_langs:,} ({other_langs/stats['total']*100:.1f}%)")
    print(f"  → Filtered out (non-English): {stats['failed_language']:,} ({stats['failed_language']/stats['total']*100:.1f}%)")

    print(f"\n☠️ Toxicity Filter:")
    print(f"  Toxic conversations: {toxic_count:,} ({toxic_count/stats['total']*100:.1f}%)")
    print(f"  → Filtered out: {stats['failed_toxic']:,} ({stats['failed_toxic']/stats['total']*100:.1f}%)")

    print(f"\n💬 Turn Count Distribution:")
    for turns in range(1, 11):
        count = turn_dist.get(turns, 0)
        if count > 0:
            print(f"  {turns} turns: {count:,} ({count/stats['total']*100:.1f}%)")
    more_than_10 = sum(count for t, count in turn_dist.items() if t > 10)
    print(f"  >10 turns: {more_than_10:,} ({more_than_10/stats['total']*100:.1f}%)")

    print(f"\n  → Too few turns (<{FILTER_CONFIG['min_turns']}): {stats['failed_too_few_turns']:,} ({stats['failed_too_few_turns']/stats['total']*100:.1f}%)")
    print(f"  → Too many turns (>{FILTER_CONFIG['max_turns']}): {stats['failed_too_many_turns']:,} ({stats['failed_too_many_turns']/stats['total']*100:.1f}%)")

    print(f"\n📏 Query Length Filter:")
    print(f"  Too short (<{FILTER_CONFIG['min_query_length']} chars): {stats['failed_query_too_short']:,} ({stats['failed_query_too_short']/stats['total']*100:.1f}%)")
    print(f"  Too long (>{FILTER_CONFIG['max_query_length']} chars): {stats['failed_query_too_long']:,} ({stats['failed_query_too_long']/stats['total']*100:.1f}%)")

    print(f"\n🔀 Filter Combination Analysis:")
    print(f"  Failed single criterion only: {sum(1 for k, v in failure_combos.items() if '+' not in k):,}")
    print(f"  Failed multiple criteria: {sum(v for k, v in failure_combos.items() if '+' in k):,}")

    print(f"\n  Top failure combinations:")
    sorted_combos = sorted(failure_combos.items(), key=lambda x: x[1], reverse=True)[:10]
    for combo, count in sorted_combos:
        print(f"    {combo}: {count:,} ({count/stats['total']*100:.1f}%)")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Calculate cumulative filter impact
    print("\n📈 Cumulative Filter Impact (if applied sequentially):")

    remaining = stats['total']

    # Language
    english_count = lang_dist.get('English', 0)
    print(f"1. After language filter (English only):")
    print(f"   Remaining: {english_count:,} / {remaining:,} ({english_count/remaining*100:.1f}%)")
    print(f"   Removed: {remaining - english_count:,} ({(remaining - english_count)/remaining*100:.1f}%)")

    # Estimate other filters on English subset
    english_and_not_toxic = stats['total'] - stats['failed_language'] - stats['failed_toxic']
    print(f"\n2. After language + toxicity filters:")
    print(f"   Estimated remaining: ~{english_and_not_toxic:,}")

    print(f"\n3. After all filters:")
    print(f"   Actually remaining: {stats['passed_all']:,} ({stats['passed_all']/stats['total']*100:.1f}%)")
    print(f"   Total filtered out: {stats['total'] - stats['passed_all']:,} ({(stats['total'] - stats['passed_all'])/stats['total']*100:.1f}%)")

    print("\n" + "=" * 70)
    print(f"\nEstimation for full dataset ({total_convs:,} conversations):")
    pass_rate = stats['passed_all'] / stats['total']
    print(f"  Expected to pass all filters: ~{int(total_convs * pass_rate):,} conversations")
    print(f"  Pass rate: ~{pass_rate*100:.1f}%")

if __name__ == "__main__":
    main()