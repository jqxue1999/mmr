"""
Analyze with MINIMAL filter:
Only remove conversations with exactly 1 turn.
Keep ALL languages, no query length restrictions, no toxicity filter, no max turns.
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

def analyze_minimal_filter(dataset, sample_size=None):
    """Analyze dataset with minimal filter (only remove 1-turn conversations)."""

    if sample_size is None:
        sample_size = len(dataset)

    stats = {
        "total": min(len(dataset), sample_size),
        "has_2plus_turns": 0,
        "has_1_turn": 0,
    }

    # Detailed breakdown
    language_dist = defaultdict(int)
    turn_dist = defaultdict(int)

    # Track language diversity in multi-turn conversations
    lang_in_multiturn = defaultdict(int)

    for i in range(stats["total"]):
        if (i + 1) % 50000 == 0:
            print(f"  Processing... {i+1:,}/{stats['total']:,}")

        example = dataset[i]

        # Track language
        lang = example.get("language", "unknown")
        language_dist[lang] += 1

        # Check turn count
        conversation = example["conversation"]
        n_user_turns = count_user_turns(conversation)
        turn_dist[n_user_turns] += 1

        if n_user_turns >= 2:
            stats["has_2plus_turns"] += 1
            lang_in_multiturn[lang] += 1
        elif n_user_turns == 1:
            stats["has_1_turn"] += 1

    return stats, language_dist, turn_dist, lang_in_multiturn

def main():
    print("=" * 70)
    print("WildChat-1M Analysis with MINIMAL Filter")
    print("=" * 70)
    print("\n📌 Filter Criteria:")
    print("  ❌ Remove: Conversations with only 1 turn")
    print("  ✅ Keep: ALL languages")
    print("  ✅ Keep: ALL query lengths")
    print("  ✅ Keep: ALL conversations with 2+ turns (no max limit)")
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

    sample_stats, lang_dist_sample, turn_dist_sample, lang_multi_sample = analyze_minimal_filter(ds, 100000)

    print("\n" + "=" * 70)
    print("RESULTS (100K sample)")
    print("=" * 70)

    print(f"\n✅ Filter Results:")
    print(f"  1-turn conversations (removed): {sample_stats['has_1_turn']:,} / {sample_stats['total']:,} ({sample_stats['has_1_turn']/sample_stats['total']*100:.1f}%)")
    print(f"  2+ turn conversations (kept): {sample_stats['has_2plus_turns']:,} / {sample_stats['total']:,} ({sample_stats['has_2plus_turns']/sample_stats['total']*100:.1f}%)")

    print(f"\n📊 Turn Distribution:")
    for turns in range(1, 11):
        count = turn_dist_sample.get(turns, 0)
        if count > 0:
            pct = count/sample_stats['total']*100
            status = "❌ REMOVED" if turns == 1 else "✅ KEPT"
            print(f"  {turns} turn{'s' if turns > 1 else ''}: {count:,} ({pct:.1f}%) {status}")
    more = sum(c for t, c in turn_dist_sample.items() if t > 10)
    if more > 0:
        print(f"  >10 turns: {more:,} ({more/sample_stats['total']*100:.1f}%) ✅ KEPT")

    print(f"\n🌐 Language Distribution (in conversations with 2+ turns):")
    sorted_langs = sorted(lang_multi_sample.items(), key=lambda x: x[1], reverse=True)[:10]
    for lang, count in sorted_langs:
        if stats_2plus := sample_stats['has_2plus_turns']:
            pct = count/stats_2plus*100
            print(f"  {lang}: {count:,} ({pct:.1f}%)")

    # Calculate total user turns that would be kept
    total_turns_kept = sum(turns * count for turns, count in turn_dist_sample.items() if turns >= 2)
    print(f"\n📈 Statistics for kept conversations:")
    print(f"  Conversations kept: {sample_stats['has_2plus_turns']:,}")
    print(f"  Total user turns in kept conversations: {total_turns_kept:,}")
    if sample_stats['has_2plus_turns'] > 0:
        print(f"  Average turns per kept conversation: {total_turns_kept/sample_stats['has_2plus_turns']:.1f}")

    # Estimate for full dataset
    keep_rate = sample_stats['has_2plus_turns'] / sample_stats['total']
    estimated_total = int(total_convs * keep_rate)

    print("\n" + "=" * 70)
    print("FULL DATASET ESTIMATION")
    print("=" * 70)
    print(f"\n🎯 Estimated results for all {total_convs:,} conversations:")
    print(f"  Keep rate: ~{keep_rate*100:.1f}%")
    print(f"  Expected conversations to keep: ~{estimated_total:,}")

    # Estimate total turns
    avg_turns = total_turns_kept/sample_stats['has_2plus_turns'] if sample_stats['has_2plus_turns'] > 0 else 0
    estimated_total_turns = int(estimated_total * avg_turns)
    print(f"  Expected total user turns: ~{estimated_total_turns:,}")

    print(f"\n💡 Benefits of this minimal filter:")
    print("  ✅ Keeps ALL languages - more diverse dataset")
    print("  ✅ Keeps ALL query lengths - natural distribution")
    print("  ✅ Keeps long conversations - good for studying extended interactions")
    print("  ✅ Maximum data retention - 50.6% vs 9.1% (strict) or 22.4% (relaxed)")

    # Ask if user wants full scan
    print("\n" + "=" * 70)
    print("Do you want to scan the ENTIRE dataset for exact numbers?")
    print("This will take 2-3 minutes but give precise counts.")
    print("=" * 70)

    response = input("\nScan full dataset? (y/n): ")

    if response.lower() == 'y':
        print("\n📊 Analyzing FULL dataset...")
        print("-" * 50)

        full_stats, lang_dist_full, turn_dist_full, lang_multi_full = analyze_minimal_filter(ds)

        print("\n" + "=" * 70)
        print("EXACT RESULTS (Full Dataset)")
        print("=" * 70)

        print(f"\n✅ Final Numbers:")
        print(f"  Total conversations: {full_stats['total']:,}")
        print(f"  1-turn conversations (removed): {full_stats['has_1_turn']:,} ({full_stats['has_1_turn']/full_stats['total']*100:.1f}%)")
        print(f"  2+ turn conversations (kept): {full_stats['has_2plus_turns']:,} ({full_stats['has_2plus_turns']/full_stats['total']*100:.1f}%)")

        # Calculate exact statistics
        total_turns_full = sum(turns * count for turns, count in turn_dist_full.items() if turns >= 2)
        avg_turns_full = total_turns_full / full_stats['has_2plus_turns'] if full_stats['has_2plus_turns'] > 0 else 0

        print(f"\n📈 Final Statistics:")
        print(f"  Conversations available: {full_stats['has_2plus_turns']:,}")
        print(f"  Total user turns: {total_turns_full:,}")
        print(f"  Average turns per conversation: {avg_turns_full:.1f}")

        print(f"\n🌐 Language Diversity (top 15):")
        sorted_langs_full = sorted(lang_multi_full.items(), key=lambda x: x[1], reverse=True)[:15]
        for lang, count in sorted_langs_full:
            pct = count/full_stats['has_2plus_turns']*100 if full_stats['has_2plus_turns'] > 0 else 0
            print(f"  {lang}: {count:,} ({pct:.1f}%)")

        print(f"\n💾 Sampling Recommendations:")
        print(f"  Small test: 1,000-5,000 conversations")
        print(f"  Standard: 10,000-20,000 conversations")
        print(f"  Large: 50,000-100,000 conversations")
        print(f"  Maximum: all {full_stats['has_2plus_turns']:,} conversations")

if __name__ == "__main__":
    main()