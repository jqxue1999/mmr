"""
Generate motivation figures for MMR paper.
Shows that query difficulty varies significantly within multi-turn conversations.
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path

# ===== Load Data =====
print("Loading pairwise scores...")
pairwise = []
with open("data/judge_scores_pairwise.jsonl") as f:
    for line in f:
        pairwise.append(json.loads(line))

print("Loading individual scores...")
individual = []
with open("data/judge_scores_individual.jsonl") as f:
    for line in f:
        individual.append(json.loads(line))

print(f"Loaded {len(pairwise)} pairwise, {len(individual)} individual scores")

# Create output dir
Path("plots").mkdir(exist_ok=True)

# ===== Figure 1: Distribution of difficulty (score_diff) across all turns =====
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pairwise score_diff distribution
diffs_pw = [r["difficulty_indicator"] for r in pairwise]
axes[0].hist(diffs_pw, bins=range(-10, 12), edgecolor='black', alpha=0.7, color='#4C72B0')
axes[0].axvline(x=0, color='red', linestyle='--', linewidth=1.5, label='Equal quality')
axes[0].axvline(x=np.mean(diffs_pw), color='orange', linestyle='-', linewidth=2,
                label=f'Mean = {np.mean(diffs_pw):.2f}')
axes[0].set_xlabel('Score Difference (Strong − Weak)', fontsize=12)
axes[0].set_ylabel('Number of Turns', fontsize=12)
axes[0].set_title('(a) Pairwise: Per-Turn Difficulty Distribution', fontsize=13)
axes[0].legend(fontsize=10)

# Individual score_diff distribution
diffs_ind = [r["score_diff"] for r in individual]
axes[1].hist(diffs_ind, bins=range(-10, 12), edgecolor='black', alpha=0.7, color='#DD8452')
axes[1].axvline(x=0, color='red', linestyle='--', linewidth=1.5, label='Equal quality')
axes[1].axvline(x=np.mean(diffs_ind), color='orange', linestyle='-', linewidth=2,
                label=f'Mean = {np.mean(diffs_ind):.2f}')
axes[1].set_xlabel('Score Difference (Strong − Weak)', fontsize=12)
axes[1].set_ylabel('Number of Turns', fontsize=12)
axes[1].set_title('(b) Individual: Per-Turn Difficulty Distribution', fontsize=13)
axes[1].legend(fontsize=10)

plt.tight_layout()
plt.savefig('plots/fig1_difficulty_distribution.png', dpi=200, bbox_inches='tight')
plt.savefig('plots/fig1_difficulty_distribution.pdf', bbox_inches='tight')
plt.close()
print("Saved fig1_difficulty_distribution")

# ===== Figure 2: Within-conversation difficulty variation =====
# Group by conversation
conv_diffs_pw = defaultdict(list)
for r in pairwise:
    conv_diffs_pw[r["conversation_hash"]].append((r["turn_idx"], r["difficulty_indicator"]))

# Calculate per-conversation range and std
conv_ranges = []
conv_stds = []
conv_num_turns = []
for conv_hash, turns in conv_diffs_pw.items():
    if len(turns) > 1:
        scores = [t[1] for t in turns]
        conv_ranges.append(max(scores) - min(scores))
        conv_stds.append(np.std(scores))
        conv_num_turns.append(len(turns))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram of within-conversation difficulty range
axes[0].hist(conv_ranges, bins=30, edgecolor='black', alpha=0.7, color='#55A868')
axes[0].axvline(x=np.mean(conv_ranges), color='red', linestyle='-', linewidth=2,
                label=f'Mean range = {np.mean(conv_ranges):.1f}')
axes[0].axvline(x=2, color='gray', linestyle='--', linewidth=1.5, label='Threshold = 2')
pct_above = sum(1 for r in conv_ranges if r > 2) / len(conv_ranges) * 100
axes[0].set_xlabel('Difficulty Range Within Conversation (max − min)', fontsize=12)
axes[0].set_ylabel('Number of Conversations', fontsize=12)
axes[0].set_title(f'(a) Within-Conv Difficulty Range ({pct_above:.0f}% > 2 pts)', fontsize=13)
axes[0].legend(fontsize=10)

# Scatter: number of turns vs difficulty range
axes[1].scatter(conv_num_turns, conv_ranges, alpha=0.3, s=15, color='#8172B3')
# Add trend line
z = np.polyfit(conv_num_turns, conv_ranges, 1)
p = np.poly1d(z)
x_line = np.linspace(min(conv_num_turns), max(conv_num_turns), 100)
axes[1].plot(x_line, p(x_line), "r-", linewidth=2, label=f'Trend (slope={z[0]:.2f})')
axes[1].set_xlabel('Number of Turns in Conversation', fontsize=12)
axes[1].set_ylabel('Difficulty Range (max − min)', fontsize=12)
axes[1].set_title('(b) More Turns → More Difficulty Variation', fontsize=13)
axes[1].legend(fontsize=10)

plt.tight_layout()
plt.savefig('plots/fig2_within_conv_variation.png', dpi=200, bbox_inches='tight')
plt.savefig('plots/fig2_within_conv_variation.pdf', bbox_inches='tight')
plt.close()
print("Saved fig2_within_conv_variation")

# ===== Figure 3: Example conversations showing difficulty trajectory =====
# Select 6 conversations with highest variation
sorted_convs = sorted(conv_diffs_pw.items(),
                       key=lambda x: max(t[1] for t in x[1]) - min(t[1] for t in x[1]) if len(x[1]) > 1 else 0,
                       reverse=True)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#CCB974']

for i, (conv_hash, turns) in enumerate(sorted_convs[:6]):
    turns.sort(key=lambda x: x[0])
    turn_indices = [t[0] for t in turns]
    difficulties = [t[1] for t in turns]

    ax = axes[i]
    ax.plot(turn_indices, difficulties, marker='o', linewidth=2, markersize=8, color=colors[i])
    ax.fill_between(turn_indices, difficulties, 0, alpha=0.15, color=colors[i])
    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1)
    ax.set_xlabel('Turn Index', fontsize=11)
    ax.set_ylabel('Difficulty (Strong − Weak)', fontsize=11)
    ax.set_title(f'Conversation {conv_hash[:8]}... ({len(turns)} turns)', fontsize=11)
    ax.set_ylim(-10, 10)
    ax.grid(True, alpha=0.2)

    # Annotate regions
    for j, (tidx, diff) in enumerate(zip(turn_indices, difficulties)):
        if diff <= 0:
            ax.annotate('weak\nok', (tidx, diff), textcoords="offset points",
                       xytext=(0, -18), ha='center', fontsize=7, color='green', alpha=0.7)
        elif diff >= 4:
            ax.annotate('need\nstrong', (tidx, diff), textcoords="offset points",
                       xytext=(0, 12), ha='center', fontsize=7, color='red', alpha=0.7)

plt.suptitle('Difficulty Varies Across Turns Within the Same Conversation',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('plots/fig3_example_conversations.png', dpi=200, bbox_inches='tight')
plt.savefig('plots/fig3_example_conversations.pdf', bbox_inches='tight')
plt.close()
print("Saved fig3_example_conversations")

# ===== Figure 4: Routing potential =====
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# (a) Pie chart: win rates
weak_wins = sum(1 for r in pairwise if r["judgment"]["winner"] == "weak")
strong_wins = sum(1 for r in pairwise if r["judgment"]["winner"] == "strong")
ties = sum(1 for r in pairwise if r["judgment"]["winner"] == "tie")

labels = ['Weak wins/ties\n(routing saves cost)', 'Strong wins\n(strong needed)']
sizes = [weak_wins + ties, strong_wins]
colors_pie = ['#55A868', '#C44E52']
explode = (0.05, 0)

axes[0].pie(sizes, explode=explode, labels=labels, colors=colors_pie, autopct='%1.1f%%',
           shadow=False, startangle=90, textprops={'fontsize': 12})
axes[0].set_title(f'(a) When Is Strong Model Actually Needed?\n(n={len(pairwise)} turns)', fontsize=13)

# (b) Average difficulty by turn position
turn_diffs = defaultdict(list)
for r in pairwise:
    if r["turn_idx"] < 15:
        turn_diffs[r["turn_idx"]].append(r["difficulty_indicator"])

positions = sorted(turn_diffs.keys())
means = [np.mean(turn_diffs[p]) for p in positions]
stds = [np.std(turn_diffs[p]) for p in positions]
counts = [len(turn_diffs[p]) for p in positions]

# Only plot positions with enough data
valid = [(p, m, s, c) for p, m, s, c in zip(positions, means, stds, counts) if c >= 50]
if valid:
    vp, vm, vs, vc = zip(*valid)
    axes[1].bar(vp, vm, yerr=vs, capsize=3, alpha=0.7, color='#4C72B0', edgecolor='black')
    axes[1].axhline(y=0, color='red', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel('Turn Position in Conversation', fontsize=12)
    axes[1].set_ylabel('Average Difficulty (Strong − Weak)', fontsize=12)
    axes[1].set_title('(b) Average Difficulty by Turn Position', fontsize=13)

    # Add count labels
    for p, m, c in zip(vp, vm, vc):
        axes[1].annotate(f'n={c}', (p, m + (0.3 if m >= 0 else -0.5)),
                        ha='center', fontsize=7, color='gray')

plt.tight_layout()
plt.savefig('plots/fig4_routing_potential.png', dpi=200, bbox_inches='tight')
plt.savefig('plots/fig4_routing_potential.pdf', bbox_inches='tight')
plt.close()
print("Saved fig4_routing_potential")

# ===== Print Summary Statistics =====
print("\n" + "="*60)
print("SUMMARY STATISTICS FOR PAPER")
print("="*60)

print(f"\nDataset: {len(set(r['conversation_hash'] for r in pairwise))} conversations, {len(pairwise)} turns")

print(f"\n--- Pairwise Results ---")
print(f"Weak wins: {weak_wins} ({weak_wins/len(pairwise)*100:.1f}%)")
print(f"Strong wins: {strong_wins} ({strong_wins/len(pairwise)*100:.1f}%)")
print(f"Ties: {ties} ({ties/len(pairwise)*100:.1f}%)")
print(f"Avg score diff: {np.mean(diffs_pw):.3f} ± {np.std(diffs_pw):.3f}")

print(f"\n--- Individual Results ---")
weak_scores = [r["weak_judgment"]["score"] for r in individual]
strong_scores = [r["strong_judgment"]["score"] for r in individual]
print(f"Weak avg score: {np.mean(weak_scores):.2f} ± {np.std(weak_scores):.2f}")
print(f"Strong avg score: {np.mean(strong_scores):.2f} ± {np.std(strong_scores):.2f}")
print(f"Avg score diff: {np.mean(diffs_ind):.3f} ± {np.std(diffs_ind):.3f}")

print(f"\n--- Within-Conversation Variation ---")
print(f"Avg difficulty range: {np.mean(conv_ranges):.2f}")
print(f"Median difficulty range: {np.median(conv_ranges):.2f}")
print(f"% conversations with range > 2: {pct_above:.1f}%")
print(f"% conversations with range > 5: {sum(1 for r in conv_ranges if r > 5)/len(conv_ranges)*100:.1f}%")

# Routing savings estimate
weak_ok_pct = (weak_wins + ties) / len(pairwise) * 100
print(f"\n--- Routing Potential ---")
print(f"Turns where weak is sufficient: {weak_ok_pct:.1f}%")
print(f"Potential cost savings: ~{weak_ok_pct:.0f}% of turns can use cheap model")

print(f"\nAll plots saved to plots/")
