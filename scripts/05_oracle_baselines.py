"""
Phase 5: Oracle Baseline Analysis
Simulate various routing strategies using ground-truth judge scores.
Produces Pareto curves (cost vs quality) for all strategies.
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path


# ===== Data Loading =====

def load_individual_scores(filepath):
    """Load individual judge scores, return list of dicts."""
    scores = []
    with open(filepath) as f:
        for line in f:
            r = json.loads(line)
            scores.append({
                "conversation_hash": r["conversation_hash"],
                "turn_idx": r["turn_idx"],
                "weak_score": r["weak_judgment"]["score"],
                "strong_score": r["strong_judgment"]["score"],
                "difficulty": r["difficulty_indicator"],
            })
    return scores


def group_by_conversation(scores):
    """Group scores by conversation_hash, sorted by turn_idx."""
    convs = defaultdict(list)
    for s in scores:
        convs[s["conversation_hash"]].append(s)
    for k in convs:
        convs[k].sort(key=lambda x: x["turn_idx"])
    return dict(convs)


# ===== Strategy Implementations =====
# Each returns list of (cost, quality) points

def strategy_all_weak(scores):
    quality = np.mean([s["weak_score"] for s in scores])
    return [(0.0, quality)]


def strategy_all_strong(scores):
    quality = np.mean([s["strong_score"] for s in scores])
    return [(1.0, quality)]


def strategy_random(scores, n_points=21, n_trials=50):
    """Sweep p_strong from 0 to 1."""
    weak = np.array([s["weak_score"] for s in scores])
    strong = np.array([s["strong_score"] for s in scores])
    n = len(scores)
    points = []
    rng = np.random.RandomState(42)

    for p in np.linspace(0, 1, n_points):
        qualities = []
        for _ in range(n_trials):
            mask = rng.random(n) < p  # True = use strong
            q = np.where(mask, strong, weak).mean()
            qualities.append(q)
        points.append((p, np.mean(qualities)))
    return points


def strategy_oracle_threshold(scores):
    """Use strong when difficulty >= threshold. Sweep threshold."""
    weak = np.array([s["weak_score"] for s in scores])
    strong = np.array([s["strong_score"] for s in scores])
    diff = np.array([s["difficulty"] for s in scores])

    points = []
    for t in np.arange(-9, 11, 0.5):
        mask = diff >= t  # True = use strong
        cost = mask.mean()
        quality = np.where(mask, strong, weak).mean()
        points.append((cost, quality))
    return points


def strategy_oracle_topk(scores):
    """Top k% hardest turns get strong model. True oracle upper bound."""
    weak = np.array([s["weak_score"] for s in scores])
    strong = np.array([s["strong_score"] for s in scores])
    diff = np.array([s["difficulty"] for s in scores])
    n = len(scores)

    # Sort by difficulty descending
    order = np.argsort(-diff)

    points = []
    for k_frac in np.linspace(0, 1, 41):
        k = int(k_frac * n)
        use_strong = np.zeros(n, dtype=bool)
        use_strong[order[:k]] = True
        cost = use_strong.mean()
        quality = np.where(use_strong, strong, weak).mean()
        points.append((cost, quality))
    return points







# ===== Evaluation Helpers =====

def compute_pareto_front(points):
    """Extract Pareto-optimal points (lower cost, higher quality is better)."""
    points = sorted(points, key=lambda p: p[0])
    pareto = []
    max_quality = -float('inf')
    for cost, quality in reversed(points):
        if quality >= max_quality:
            pareto.append((cost, quality))
            max_quality = quality
    return list(reversed(pareto))


def find_cost_at_quality(points, target_quality):
    """Find minimum cost to achieve at least target_quality."""
    pareto = compute_pareto_front(points)
    for cost, quality in pareto:
        if quality >= target_quality:
            return cost
    return 1.0  # need all-strong


def compute_auc(points):
    """Area under the cost-quality curve using trapezoidal rule."""
    pareto = compute_pareto_front(points)
    if len(pareto) < 2:
        return 0.0
    costs = [p[0] for p in pareto]
    quals = [p[1] for p in pareto]
    return float(np.trapezoid(quals, costs))


# ===== Plotting =====

def plot_pareto_curves(strategies, output_dir):
    """Plot all strategy Pareto curves on a single figure."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    style = {
        "All-Weak": {"color": "#55A868", "marker": "s", "ms": 12, "zorder": 10},
        "All-Strong": {"color": "#C44E52", "marker": "s", "ms": 12, "zorder": 10},
        "Random": {"color": "#CCCCCC", "marker": ".", "ms": 4, "ls": "--", "lw": 1.5},
        "Oracle-Threshold": {"color": "#4C72B0", "marker": "o", "ms": 3, "ls": "-", "lw": 2},
        "Oracle-TopK": {"color": "#DD8452", "marker": "*", "ms": 5, "ls": "-", "lw": 2.5},
    }

    for name, points in strategies.items():
        s = style.get(name, {"color": "gray", "marker": "o", "ms": 4})
        costs = [p[0] for p in points]
        quals = [p[1] for p in points]
        if len(points) == 1:
            ax.scatter(costs, quals, color=s["color"], marker=s["marker"],
                      s=s["ms"]**2, zorder=s.get("zorder", 5), label=name)
        else:
            ax.plot(costs, quals, color=s["color"], marker=s.get("marker", "o"),
                   markersize=s.get("ms", 4), linestyle=s.get("ls", "-"),
                   linewidth=s.get("lw", 1.5), label=name, alpha=0.85)

    ax.set_xlabel("Cost (Fraction of Turns Using Strong Model)", fontsize=13)
    ax.set_ylabel("Average Quality Score", fontsize=13)
    ax.set_title("Routing Strategy Comparison: Cost vs Quality Pareto Curves", fontsize=14)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.02, 1.02)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/pareto_oracle.png", dpi=200, bbox_inches="tight")
    plt.savefig(f"{output_dir}/pareto_oracle.pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved pareto_oracle.png/pdf")


# ===== Main =====

def main(args):
    print("Loading individual judge scores...")
    scores = load_individual_scores(args.input)
    conv_data = group_by_conversation(scores)
    print(f"Loaded {len(scores)} turns from {len(conv_data)} conversations")

    # Compute all strategies
    print("\nComputing strategies...")
    strategies = {}

    strategies["All-Weak"] = strategy_all_weak(scores)
    strategies["All-Strong"] = strategy_all_strong(scores)
    strategies["Random"] = strategy_random(scores)
    strategies["Oracle-Threshold"] = strategy_oracle_threshold(scores)
    strategies["Oracle-TopK"] = strategy_oracle_topk(scores)

    # Plot
    Path(args.plots_dir).mkdir(exist_ok=True)
    plot_pareto_curves(strategies, args.plots_dir)

    # Summary table
    strong_quality = strategies["All-Strong"][0][1]
    weak_quality = strategies["All-Weak"][0][1]

    print("\n" + "=" * 70)
    print("ORACLE BASELINE RESULTS")
    print("=" * 70)
    print(f"\nAll-Weak quality:  {weak_quality:.3f}")
    print(f"All-Strong quality: {strong_quality:.3f}")

    print(f"\n{'Strategy':<22} {'AUC':>6} {'Cost@90%':>9} {'Cost@95%':>9} {'Cost@99%':>9}")
    print("-" * 60)

    targets = {
        "90%": 0.90 * strong_quality,
        "95%": 0.95 * strong_quality,
        "99%": 0.99 * strong_quality,
    }

    for name, points in strategies.items():
        if len(points) < 2:
            continue
        auc = compute_auc(points)
        c90 = find_cost_at_quality(points, targets["90%"])
        c95 = find_cost_at_quality(points, targets["95%"])
        c99 = find_cost_at_quality(points, targets["99%"])
        print(f"{name:<22} {auc:>6.3f} {c90:>8.1%} {c95:>8.1%} {c99:>8.1%}")

    # Save results
    output = {
        "strong_quality": strong_quality,
        "weak_quality": weak_quality,
        "strategies": {name: pts for name, pts in strategies.items()},
        "targets": targets,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Oracle baseline analysis for routing strategies")
    parser.add_argument("--input",
                       default="/blue/qi855292.ucf/ji757406.ucf/mmr_results/judge_scores_individual.jsonl")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--output", default="data/oracle_baselines.json")
    args = parser.parse_args()
    main(args)
