"""
Phase 7: Heuristic Router Training & Evaluation

Trains sklearn-based routers (Logistic Regression, Random Forest, Gradient
Boosting) on extracted features to predict routing decisions.

Experiment matrix: 3 models x 3 feature sets x 3 label thresholds = 27 configs.
Each produces a Pareto curve by sweeping predict_proba threshold.

Output: plots/pareto_heuristic.png, plots/pareto_combined.png
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler


# ── Feature Set Definitions ───────────────────────────────────────────────

QUERY_FEATURES = [
    "query_len_chars", "query_len_words", "query_len_sentences",
    "has_question_mark", "question_mark_count",
    "has_code", "has_math", "has_url",
    "avg_word_length", "uppercase_ratio", "special_char_ratio", "newline_count",
]

CONTEXT_FEATURES = [
    "num_prior_turns", "total_prior_context_chars",
    "avg_prior_query_len", "avg_prior_response_len",
    "is_first_turn", "turn_position_ratio",
]

DEPENDENCY_FEATURES = [
    "has_pronoun_reference", "has_continuation_marker",
    "has_correction_marker", "has_elaboration_request",
    "self_contained_score", "word_overlap_prev_query",
    "word_overlap_prev_response", "is_short_query",
]

FEATURE_SETS = {
    "query_only": QUERY_FEATURES,
    "query_context": QUERY_FEATURES + CONTEXT_FEATURES,
    "all": QUERY_FEATURES + CONTEXT_FEATURES + DEPENDENCY_FEATURES,
}


# ── Data Loading ──────────────────────────────────────────────────────────

def load_features(filepath):
    """Load features.jsonl into a list of dicts."""
    entries = []
    with open(filepath) as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


def entries_to_dataframe(entries):
    """Convert feature entries to a flat DataFrame."""
    rows = []
    for e in entries:
        row = {"conversation_hash": e["conversation_hash"], "turn_idx": e["turn_idx"]}
        row.update(e["features"])
        row["weak_score"] = e["weak_score"]
        row["strong_score"] = e["strong_score"]
        row["difficulty"] = e["difficulty"]
        row["label_t2"] = e["label_t2"]
        row["label_t3"] = e["label_t3"]
        row["label_t4"] = e["label_t4"]
        rows.append(row)
    return pd.DataFrame(rows)


# ── Router Training & Evaluation ──────────────────────────────────────────

def get_model(model_type):
    if model_type == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    elif model_type == "random_forest":
        return RandomForestClassifier(n_estimators=200, max_depth=10,
                                      class_weight='balanced', random_state=42)
    elif model_type == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                          learning_rate=0.1, random_state=42)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def sweep_threshold_for_pareto(probs, weak_scores, strong_scores, n_thresholds=50):
    """Sweep probability threshold to get (cost, quality) points."""
    points = []
    for thresh in np.linspace(0, 1, n_thresholds):
        use_strong = probs >= thresh
        cost = use_strong.mean()
        quality = np.where(use_strong, strong_scores, weak_scores).mean()
        points.append((float(cost), float(quality)))
    return points


def evaluate_router(model, scaler, X_test, y_test, weak_scores, strong_scores, feature_cols):
    """Evaluate a trained router, return Pareto points and classification metrics."""
    X_scaled = scaler.transform(X_test[feature_cols].values)
    probs = model.predict_proba(X_scaled)[:, 1]
    preds = (probs >= 0.5).astype(int)

    # Classification metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)) if len(set(y_test)) > 1 else 0.0,
    }

    # Pareto points
    pareto_points = sweep_threshold_for_pareto(probs, weak_scores, strong_scores)

    return pareto_points, metrics


def run_single_experiment(df_train, df_test, model_type, feature_set_name, label_threshold):
    """Run one experiment configuration."""
    feature_cols = FEATURE_SETS[feature_set_name]
    label_col = f"label_t{label_threshold}"

    X_train = df_train[feature_cols].values
    y_train = df_train[label_col].values
    X_test_df = df_test
    y_test = df_test[label_col].values
    weak_scores = df_test["weak_score"].values
    strong_scores = df_test["strong_score"].values

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train
    model = get_model(model_type)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    pareto_points, metrics = evaluate_router(
        model, scaler, X_test_df, y_test, weak_scores, strong_scores, feature_cols
    )

    # Feature importance
    if model_type == "logistic_regression":
        importance = dict(zip(feature_cols, np.abs(model.coef_[0])))
    elif hasattr(model, 'feature_importances_'):
        importance = dict(zip(feature_cols, model.feature_importances_))
    else:
        importance = {}

    return pareto_points, metrics, importance


# ── Plotting ──────────────────────────────────────────────────────────────

def plot_heuristic_pareto(results, output_dir):
    """Plot Pareto curves for heuristic routers, grouped by feature set."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    colors = {
        "logistic_regression": "#1f77b4",
        "random_forest": "#2ca02c",
        "gradient_boosting": "#d62728",
    }
    labels_nice = {
        "logistic_regression": "Logistic Reg.",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boost.",
    }

    for i, feature_set in enumerate(["query_only", "query_context", "all"]):
        ax = axes[i]
        for model_type in ["logistic_regression", "random_forest", "gradient_boosting"]:
            # Use best label threshold for each model
            best_key = None
            best_auc = -1
            for t in [2, 3, 4]:
                key = f"{model_type}_{feature_set}_t{t}"
                if key in results:
                    auc = results[key]["metrics"]["roc_auc"]
                    if auc > best_auc:
                        best_auc = auc
                        best_key = key

            if best_key and best_key in results:
                points = results[best_key]["pareto"]
                costs, quals = zip(*points)
                ax.plot(costs, quals, color=colors[model_type],
                       label=f"{labels_nice[model_type]} (AUC={best_auc:.3f})",
                       lw=1.5, alpha=0.8)

        ax.set_xlabel("Cost (Fraction Strong)", fontsize=12)
        ax.set_title(f"Features: {feature_set}", fontsize=13)
        ax.legend(fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.2)
        ax.set_xlim(-0.02, 1.02)

    axes[0].set_ylabel("Average Quality Score", fontsize=12)
    plt.suptitle("Heuristic Router Pareto Curves", fontsize=14)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(f"{output_dir}/pareto_heuristic.{ext}", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved pareto_heuristic.png/pdf")


def plot_combined_pareto(oracle_results, heuristic_results, output_dir):
    """Overlay best heuristic routers on oracle curves."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    # Oracle curves
    if oracle_results:
        oracle_styles = {
            "All-Weak": {"color": "#55A868", "marker": "s", "ms": 12, "zorder": 10},
            "All-Strong": {"color": "#C44E52", "marker": "s", "ms": 12, "zorder": 10},
            "Oracle-TopK": {"color": "#DD8452", "marker": "*", "ms": 5, "ls": "-", "lw": 2.5},
            "Oracle-Threshold": {"color": "#4C72B0", "marker": "o", "ms": 3, "ls": "-", "lw": 2},
            "Random": {"color": "#CCCCCC", "marker": ".", "ms": 3, "ls": "--", "lw": 1.5},
            "Static-Oracle": {"color": "#8172B3", "marker": "D", "ms": 3, "ls": "-.", "lw": 1.5},
        }
        strategies = oracle_results.get("strategies", {})
        for name in ["Oracle-TopK", "Oracle-Threshold", "Random", "Static-Oracle", "All-Weak", "All-Strong"]:
            if name not in strategies:
                continue
            points = strategies[name]
            s = oracle_styles.get(name, {})
            costs, quals = zip(*points)
            if len(points) == 1:
                ax.scatter(costs, quals, color=s.get("color", "gray"),
                          marker=s.get("marker", "o"), s=s.get("ms", 8)**2,
                          zorder=s.get("zorder", 5), label=name)
            else:
                ax.plot(costs, quals, color=s.get("color", "gray"),
                       marker=s.get("marker", "o"), markersize=s.get("ms", 4),
                       linestyle=s.get("ls", "-"), linewidth=s.get("lw", 1.5),
                       label=name, alpha=0.6)

    # Best heuristic routers (one per feature set)
    heuristic_colors = {"query_only": "#e377c2", "query_context": "#17becf", "all": "#bcbd22"}
    for feature_set in ["query_only", "query_context", "all"]:
        best_key = None
        best_auc = -1
        for key, val in heuristic_results.items():
            if feature_set in key:
                auc = val["metrics"]["roc_auc"]
                if auc > best_auc:
                    best_auc = auc
                    best_key = key
        if best_key:
            points = heuristic_results[best_key]["pareto"]
            costs, quals = zip(*points)
            model_name = best_key.split("_")[0]
            if model_name == "gradient":
                model_name = "GB"
            elif model_name == "logistic":
                model_name = "LR"
            elif model_name == "random":
                model_name = "RF"
            ax.plot(costs, quals, color=heuristic_colors[feature_set],
                   lw=2, label=f"Heuristic ({feature_set}, {model_name})")

    ax.set_xlabel("Cost (Fraction of Turns Using Strong Model)", fontsize=13)
    ax.set_ylabel("Average Quality Score", fontsize=13)
    ax.set_title("Combined Pareto: Oracle vs Heuristic Routers", fontsize=14)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(f"{output_dir}/pareto_combined.{ext}", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved pareto_combined.png/pdf")


def print_feature_importance(all_importances, top_k=10):
    """Print top features across experiments."""
    print("\n" + "="*60)
    print("FEATURE IMPORTANCE (averaged across experiments)")
    print("="*60)

    # Average importance across all experiments
    avg_imp = {}
    for exp_name, imp in all_importances.items():
        for feat, val in imp.items():
            if feat not in avg_imp:
                avg_imp[feat] = []
            avg_imp[feat].append(val)

    avg_imp = {k: np.mean(v) for k, v in avg_imp.items()}
    sorted_feats = sorted(avg_imp.items(), key=lambda x: -x[1])

    for i, (feat, val) in enumerate(sorted_feats[:top_k]):
        print(f"  {i+1:2d}. {feat:<35s} {val:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/features.jsonl")
    parser.add_argument("--split", default="data/train_test_split.json")
    parser.add_argument("--oracle-results", default="data/oracle_baselines.json",
        help="Oracle results for combined plot")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--output", default="data/heuristic_results.json")
    args = parser.parse_args()

    os.makedirs(args.plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Load data
    print("Loading features...")
    entries = load_features(args.features)
    df = entries_to_dataframe(entries)
    print(f"  {len(df)} turns, {len(df.columns)} columns")

    print("Loading train/test split...")
    with open(args.split) as f:
        split = json.load(f)
    train_set = set(split["train"])
    test_set = set(split["test"])

    df_train = df[df["conversation_hash"].isin(train_set)].copy()
    df_test = df[df["conversation_hash"].isin(test_set)].copy()
    print(f"  Train: {len(df_train)} turns, Test: {len(df_test)} turns")

    # Run all experiments
    print("\nRunning experiments...")
    results = {}
    all_importances = {}

    for label_threshold in [2, 3, 4]:
        for feature_set in ["query_only", "query_context", "all"]:
            for model_type in ["logistic_regression", "random_forest", "gradient_boosting"]:
                name = f"{model_type}_{feature_set}_t{label_threshold}"
                pareto, metrics, importance = run_single_experiment(
                    df_train, df_test, model_type, feature_set, label_threshold
                )
                results[name] = {"pareto": pareto, "metrics": metrics}
                all_importances[name] = importance
                print(f"  {name}: AUC={metrics['roc_auc']:.3f} F1={metrics['f1']:.3f} Acc={metrics['accuracy']:.3f}")

    # Summary
    print("\n" + "="*70)
    print("BEST CONFIGURATIONS")
    print("="*70)
    for feature_set in ["query_only", "query_context", "all"]:
        best_name = max(
            [k for k in results if feature_set in k],
            key=lambda k: results[k]["metrics"]["roc_auc"]
        )
        m = results[best_name]["metrics"]
        print(f"  {feature_set:<15s}: {best_name} (AUC={m['roc_auc']:.3f}, F1={m['f1']:.3f})")

    print_feature_importance(all_importances)

    # Plot
    print("\nGenerating plots...")
    plot_heuristic_pareto(results, args.plots_dir)

    # Combined plot with oracle
    oracle_results = None
    if os.path.exists(args.oracle_results):
        with open(args.oracle_results) as f:
            oracle_results = json.load(f)
    plot_combined_pareto(oracle_results, results, args.plots_dir)

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
