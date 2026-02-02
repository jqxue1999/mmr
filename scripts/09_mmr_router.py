"""
Phase 9: MMR Router — Multi-turn Model Router

Two router variants that use structured context features for routing:

1. Feature-Only (--mode feature-only): sklearn classifiers on 26 handcrafted features
   - LogisticRegression, RandomForest, GradientBoosting
   - No GPU needed, runs on login node

2. Feature-BERT (--mode feature-bert): BERT query encoder + structured features
   - BERT [CLS] (768d) concat features (26d) → MLP → sigmoid
   - Query tokenization identical to RouteLLM BERT baseline (max_length=128)
   - Context enters as compressed numeric features, not raw text
   - GPU recommended

Evaluation: AUC, F1, Accuracy, Pareto curves, stratified (first vs later turns).
Output: plots/pareto_mmr.png, data/mmr_results.json
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


# ── Data Loading ──────────────────────────────────────────────────────────

FEATURE_NAMES = [
    'query_len_chars', 'query_len_words', 'query_len_sentences',
    'has_question_mark', 'question_mark_count', 'has_code', 'has_math',
    'has_url', 'avg_word_length', 'uppercase_ratio', 'special_char_ratio',
    'newline_count', 'num_prior_turns', 'total_prior_context_chars',
    'avg_prior_query_len', 'avg_prior_response_len', 'is_first_turn',
    'turn_position_ratio', 'has_pronoun_reference', 'has_continuation_marker',
    'has_correction_marker', 'has_elaboration_request', 'self_contained_score',
    'word_overlap_prev_query', 'word_overlap_prev_response', 'is_short_query',
]


def load_data(features_path, split_path, label_threshold=3):
    """Load features and split into train/test arrays."""
    entries = []
    with open(features_path) as f:
        for line in f:
            entries.append(json.loads(line))

    with open(split_path) as f:
        split = json.load(f)

    train_set = set(split["train"])
    test_set = set(split["test"])

    label_col = f"label_t{label_threshold}"

    train_rows, test_rows = [], []
    for e in entries:
        ch = e["conversation_hash"]
        feats = [e["features"][fn] for fn in FEATURE_NAMES]
        row = {
            "features": feats,
            "label": e[label_col],
            "weak_score": e["weak_score"],
            "strong_score": e["strong_score"],
            "turn_idx": e["turn_idx"],
            "conversation_hash": ch,
        }
        if ch in train_set:
            train_rows.append(row)
        elif ch in test_set:
            test_rows.append(row)

    def to_arrays(rows):
        X = np.array([r["features"] for r in rows], dtype=np.float32)
        y = np.array([r["label"] for r in rows], dtype=np.float32)
        weak = np.array([r["weak_score"] for r in rows], dtype=np.float32)
        strong = np.array([r["strong_score"] for r in rows], dtype=np.float32)
        turns = np.array([r["turn_idx"] for r in rows], dtype=np.int32)
        hashes = [r["conversation_hash"] for r in rows]
        return X, y, weak, strong, turns, hashes

    return to_arrays(train_rows), to_arrays(test_rows)


def train_val_split(X, y, hashes, val_frac=0.1, seed=42):
    """Split train into train/val by conversation hash."""
    unique_convs = list(set(hashes))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_convs)
    val_size = max(1, int(len(unique_convs) * val_frac))
    val_convs = set(unique_convs[:val_size])

    val_mask = np.array([h in val_convs for h in hashes])
    train_mask = ~val_mask
    return (X[train_mask], y[train_mask]), (X[val_mask], y[val_mask])


# ── Evaluation Helpers ────────────────────────────────────────────────────

def sweep_threshold_for_pareto(probs, weak_scores, strong_scores, n_thresholds=50):
    """Sweep probability threshold to get (cost, quality) Pareto points."""
    points = []
    for thresh in np.linspace(0, 1, n_thresholds):
        use_strong = probs >= thresh
        cost = float(use_strong.mean())
        quality = float(np.where(use_strong, strong_scores, weak_scores).mean())
        points.append((cost, quality))
    return points


def evaluate_router(name, probs, labels, weak_scores, strong_scores):
    """Evaluate a router, return Pareto points and classification metrics."""
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probs)) if len(set(labels)) > 1 else 0.0,
    }
    pareto_points = sweep_threshold_for_pareto(probs, weak_scores, strong_scores)
    print(f"  {name}: AUC={metrics['roc_auc']:.3f} F1={metrics['f1']:.3f} Acc={metrics['accuracy']:.3f}")
    return pareto_points, metrics


def stratified_evaluation(name, probs, labels, turn_indices):
    """Evaluate AUC separately for first-turn (t=0) and later turns (t>0)."""
    first_mask = turn_indices == 0
    later_mask = turn_indices > 0

    results = {}
    for subset_name, mask in [("first_turn", first_mask), ("later_turns", later_mask)]:
        sub_probs = probs[mask]
        sub_labels = labels[mask]
        if len(set(sub_labels)) > 1:
            auc = roc_auc_score(sub_labels, sub_probs)
        else:
            auc = 0.0
        results[subset_name] = {"auc": float(auc), "n": int(mask.sum())}
        print(f"  {name} [{subset_name}]: AUC={auc:.3f} (n={mask.sum()})")

    return results


# ── Feature-Only Routers (sklearn) ────────────────────────────────────────

def run_feature_only(X_train, y_train, X_test, y_test, weak_test, strong_test,
                     turn_test, hashes_train):
    """Train and evaluate sklearn feature-only routers."""
    # Standardize features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Train/val split for model selection
    (X_tr, y_tr), (X_va, y_va) = train_val_split(
        X_train_s, y_train, hashes_train
    )
    print(f"  Feature-Only: train={len(X_tr)}, val={len(X_va)}, test={len(X_test_s)}")

    models = {
        "Feat-LR": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "Feat-RF": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=20,
            random_state=42, n_jobs=-1
        ),
        "Feat-GB": GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            min_samples_leaf=20, subsample=0.8, random_state=42
        ),
    }

    results = {}
    for name, clf in models.items():
        print(f"\n  Training {name}...")
        clf.fit(X_tr, y_tr)

        # Val AUC
        val_probs = clf.predict_proba(X_va)[:, 1]
        val_auc = roc_auc_score(y_va, val_probs) if len(set(y_va)) > 1 else 0.0
        print(f"    Val AUC: {val_auc:.3f}")

        # Test evaluation
        test_probs = clf.predict_proba(X_test_s)[:, 1]
        pareto, metrics = evaluate_router(name, test_probs, y_test, weak_test, strong_test)
        metrics["val_auc"] = float(val_auc)

        # Stratified
        strat = stratified_evaluation(name, test_probs, y_test, turn_test)

        # Feature importances for tree models
        if hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            top_idx = np.argsort(importances)[::-1][:10]
            print(f"    Top features:")
            for i in top_idx:
                print(f"      {FEATURE_NAMES[i]}: {importances[i]:.4f}")
            metrics["top_features"] = {FEATURE_NAMES[i]: float(importances[i]) for i in top_idx}
        elif hasattr(clf, "coef_"):
            coefs = np.abs(clf.coef_[0])
            top_idx = np.argsort(coefs)[::-1][:10]
            print(f"    Top features (|coef|):")
            for i in top_idx:
                print(f"      {FEATURE_NAMES[i]}: {clf.coef_[0][i]:+.4f}")
            metrics["top_features"] = {FEATURE_NAMES[i]: float(clf.coef_[0][i]) for i in top_idx}

        results[name] = {"pareto": pareto, "metrics": metrics, "stratified": strat}

    return results


# ── Feature-Augmented BERT ────────────────────────────────────────────────

def run_feature_bert(X_train_feat, y_train, hashes_train,
                     X_test_feat, y_test, weak_test, strong_test, turn_test,
                     train_queries, test_queries, args):
    """Train BERT + features model on GPU."""
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from transformers import BertTokenizer, BertModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Using device: {device}")

    # Standardize features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train_feat)
    X_test_s = scaler.transform(X_test_feat)

    n_features = X_train_s.shape[1]

    # Train/val split
    unique_convs = list(set(hashes_train))
    rng = np.random.RandomState(42)
    rng.shuffle(unique_convs)
    val_size = max(1, int(len(unique_convs) * 0.1))
    val_convs = set(unique_convs[:val_size])
    val_mask = np.array([h in val_convs for h in hashes_train])
    train_mask = ~val_mask

    train_queries_actual = [q for q, m in zip(train_queries, train_mask) if m]
    val_queries_list = [q for q, m in zip(train_queries, val_mask) if m]

    print(f"  Feature-BERT: train={train_mask.sum()}, val={val_mask.sum()}, "
          f"test={len(X_test_s)}, n_features={n_features}")

    # Dataset
    class FeatureBERTDataset(Dataset):
        def __init__(self, queries, features, labels, tokenizer, max_length=128):
            self.queries = queries
            self.features = features
            self.labels = labels
            self.tokenizer = tokenizer
            self.max_length = max_length

        def __len__(self):
            return len(self.queries)

        def __getitem__(self, idx):
            encoding = self.tokenizer(
                self.queries[idx],
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": encoding["input_ids"].squeeze(0),
                "attention_mask": encoding["attention_mask"].squeeze(0),
                "features": torch.tensor(self.features[idx], dtype=torch.float32),
                "label": torch.tensor(self.labels[idx], dtype=torch.float32),
            }

    # Model
    class FeatureBERTModel(nn.Module):
        def __init__(self, model_name, n_features, freeze_layers=8, dropout=0.1):
            super().__init__()
            self.bert = BertModel.from_pretrained(model_name)
            hidden_size = self.bert.config.hidden_size  # 768

            for param in self.bert.embeddings.parameters():
                param.requires_grad = False
            for i in range(freeze_layers):
                for param in self.bert.encoder.layer[i].parameters():
                    param.requires_grad = False

            self.dropout = nn.Dropout(dropout)
            # MLP: [CLS](768) + features(N) → 128 → 1
            self.fc1 = nn.Linear(hidden_size + n_features, 128)
            self.fc2 = nn.Linear(128, 1)
            self.relu = nn.ReLU()

        def forward(self, input_ids, attention_mask, features):
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            cls_output = outputs.last_hidden_state[:, 0, :]  # [B, 768]
            combined = torch.cat([cls_output, features], dim=1)  # [B, 768+N]
            combined = self.dropout(combined)
            hidden = self.relu(self.fc1(combined))
            hidden = self.dropout(hidden)
            logits = self.fc2(hidden)
            return logits.squeeze(-1)

    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    model = FeatureBERTModel(
        args.bert_model, n_features,
        freeze_layers=args.freeze_layers, dropout=0.1
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {trainable:,} trainable / {total:,} total")

    train_dataset = FeatureBERTDataset(
        train_queries_actual, X_train_s[train_mask], y_train[train_mask],
        tokenizer, max_length=args.max_length
    )
    val_dataset = FeatureBERTDataset(
        val_queries_list, X_train_s[val_mask], y_train[val_mask],
        tokenizer, max_length=args.max_length
    )
    test_dataset = FeatureBERTDataset(
        test_queries, X_test_s, y_test,
        tokenizer, max_length=args.max_length
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Training
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=0.01
    )
    criterion = nn.BCEWithLogitsLoss()
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_auc = 0.0
    best_state = None
    no_improve = 0

    print(f"  Training: {len(train_loader)} batches/epoch, {args.epochs} epochs max")
    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            features = batch["features"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask, features)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / max(n_batches, 1)

        # Validate
        model.eval()
        val_probs, val_labels = [], []
        val_loss_total = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                features = batch["features"].to(device)
                labels = batch["label"].to(device)
                logits = model(input_ids, attention_mask, features)
                loss = criterion(logits, labels)
                val_loss_total += loss.item()
                val_n += 1
                val_probs.extend(torch.sigmoid(logits).cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_auc = roc_auc_score(val_labels, val_probs) if len(set(val_labels)) > 1 else 0.0
        val_loss = val_loss_total / max(val_n, 1)
        print(f"  Epoch {epoch+1}/{args.epochs}: train_loss={avg_train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  Early stopping at epoch {epoch+1} (best AUC={best_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Best validation AUC: {best_auc:.4f}")

    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save({"model_state": model.state_dict(), "scaler_mean": scaler.mean_.tolist(),
                     "scaler_scale": scaler.scale_.tolist()}, args.save_model)
        print(f"  Model saved to {args.save_model}")

    # Predict on test
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            features = batch["features"].to(device)
            logits = model(input_ids, attention_mask, features)
            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
    test_probs = np.array(all_probs)

    pareto, metrics = evaluate_router("Feat-BERT", test_probs, y_test, weak_test, strong_test)
    metrics["val_auc"] = float(best_auc)
    strat = stratified_evaluation("Feat-BERT", test_probs, y_test, turn_test)

    return {"Feat-BERT": {"pareto": pareto, "metrics": metrics, "stratified": strat}}


# ── Plotting ──────────────────────────────────────────────────────────────

def plot_mmr_pareto(mmr_results, oracle_results, routellm_results, output_dir):
    """Combined Pareto plot: Oracle + RouteLLM baselines + our routers."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Oracle curves
    if oracle_results:
        oracle_styles = {
            "All-Weak": {"color": "#55A868", "marker": "s", "ms": 12, "zorder": 10},
            "All-Strong": {"color": "#C44E52", "marker": "s", "ms": 12, "zorder": 10},
            "Oracle-TopK": {"color": "#DD8452", "marker": "*", "ms": 5, "ls": "-", "lw": 2.5},
            "Oracle-Threshold": {"color": "#4C72B0", "marker": "o", "ms": 3, "ls": "-", "lw": 2},
            "Random": {"color": "#CCCCCC", "marker": ".", "ms": 3, "ls": "--", "lw": 1.5},
        }
        strategies = oracle_results.get("strategies", {})
        for name in ["Oracle-TopK", "Oracle-Threshold", "Random", "All-Weak", "All-Strong"]:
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

    # RouteLLM baselines (BERT only for clarity)
    if routellm_results:
        for key in ["BERT"]:
            if key not in routellm_results:
                continue
            val = routellm_results[key]
            points = val["pareto"]
            if not points:
                continue
            costs, quals = zip(*points)
            auc = val.get("metrics", {}).get("roc_auc", 0)
            ax.plot(costs, quals, color="#e377c2", linestyle="--", lw=1.5,
                   label=f"RouteLLM-BERT (AUC={auc:.3f})", alpha=0.7)

    # MMR results
    mmr_colors = {
        "Feat-LR": "#2ca02c",
        "Feat-RF": "#ff7f0e",
        "Feat-GB": "#9467bd",
        "Feat-BERT": "#d62728",
        "CATR-Context": "#bcbd22",
    }
    mmr_styles = {
        "Feat-LR": {"ls": "-.", "lw": 1.5},
        "Feat-RF": {"ls": "-.", "lw": 1.5},
        "Feat-GB": {"ls": "-.", "lw": 1.5},
        "Feat-BERT": {"ls": "-", "lw": 2.5},
        "CATR-Context": {"ls": ":", "lw": 1.5},
    }
    for key in ["CATR-Context", "Feat-LR", "Feat-RF", "Feat-GB", "Feat-BERT"]:
        if key not in mmr_results:
            continue
        val = mmr_results[key]
        points = val["pareto"]
        if not points:
            continue
        costs, quals = zip(*points)
        color = mmr_colors.get(key, "#d62728")
        style = mmr_styles.get(key, {"ls": "-", "lw": 2})
        auc = val.get("metrics", {}).get("roc_auc", 0)
        zorder = 8 if key == "Feat-BERT" else 6
        ax.plot(costs, quals, color=color, linestyle=style["ls"],
               linewidth=style["lw"], label=f"{key} (AUC={auc:.3f})", zorder=zorder)

    ax.set_xlabel("Cost (Fraction of Turns Using Strong Model)", fontsize=13)
    ax.set_ylabel("Average Quality Score", fontsize=13)
    ax.set_title("MMR: Feature-Aware Routers vs Baselines", fontsize=14)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(f"{output_dir}/pareto_mmr.{ext}", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved pareto_mmr.png/pdf")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["feature-only", "feature-bert", "all"],
                        default="all", help="Which routers to run")
    parser.add_argument("--conversations", default="data/sampled_conversations.jsonl")
    parser.add_argument("--features", default="data/features.jsonl")
    parser.add_argument("--split", default="data/train_test_split.json")
    parser.add_argument("--oracle-results", default="data/oracle_baselines.json")
    parser.add_argument("--routellm-results", default="data/routellm_results.json")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--output", default="data/mmr_results.json")
    parser.add_argument("--label-threshold", type=int, default=3)
    # BERT params (for feature-bert mode)
    parser.add_argument("--bert-model", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--freeze-layers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--save-model", default=None)
    args = parser.parse_args()

    os.makedirs(args.plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────
    print("Loading data...")
    (X_train, y_train, weak_train, strong_train, turn_train, hash_train), \
    (X_test, y_test, weak_test, strong_test, turn_test, hash_test) = \
        load_data(args.features, args.split, args.label_threshold)

    print(f"  Train: {len(X_train)} turns, Test: {len(X_test)} turns")
    print(f"  Features: {X_train.shape[1]}")
    print(f"  Label: t{args.label_threshold} "
          f"(train pos: {y_train.mean():.1%}, test pos: {y_test.mean():.1%})")
    print(f"  Test: {(turn_test == 0).sum()} first-turn, {(turn_test > 0).sum()} later-turn")

    results = {}

    # Load existing CATR-Context results if available
    if os.path.exists(args.output):
        with open(args.output) as f:
            old_results = json.load(f)
        if "CATR-Context" in old_results:
            results["CATR-Context"] = old_results["CATR-Context"]
            print(f"  Loaded existing CATR-Context results (AUC={old_results['CATR-Context']['metrics']['roc_auc']:.3f})")

    # ── Feature-Only Routers ─────────────────────────────────────────
    if args.mode in ("feature-only", "all"):
        print(f"\n{'='*60}")
        print("Feature-Only Routers (sklearn)")
        print(f"{'='*60}")
        feat_results = run_feature_only(
            X_train, y_train, X_test, y_test,
            weak_test, strong_test, turn_test, hash_train
        )
        results.update(feat_results)

    # ── Feature-BERT Router ──────────────────────────────────────────
    if args.mode in ("feature-bert", "all"):
        print(f"\n{'='*60}")
        print("Feature-Augmented BERT Router")
        print(f"{'='*60}")

        # Need query texts for BERT
        print("  Loading query texts...")
        entries = []
        with open(args.features) as f:
            for line in f:
                entries.append(json.loads(line))

        convs = {}
        with open(args.conversations) as f:
            for line in f:
                obj = json.loads(line)
                convs[obj["conversation_hash"]] = obj["conversation"]

        with open(args.split) as f:
            split = json.load(f)
        train_set = set(split["train"])
        test_set = set(split["test"])

        train_queries, test_queries = [], []
        for e in entries:
            ch = e["conversation_hash"]
            if ch not in convs:
                continue
            conversation = convs[ch]
            user_msgs = [m["content"] for m in conversation if m["role"] == "user"]
            tidx = e["turn_idx"]
            if tidx >= len(user_msgs):
                continue
            query = user_msgs[tidx]
            if ch in train_set:
                train_queries.append(query)
            elif ch in test_set:
                test_queries.append(query)

        print(f"  Loaded {len(train_queries)} train, {len(test_queries)} test queries")

        fb_results = run_feature_bert(
            X_train, y_train, hash_train,
            X_test, y_test, weak_test, strong_test, turn_test,
            train_queries, test_queries, args
        )
        results.update(fb_results)

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")

    routellm_results = None
    if os.path.exists(args.routellm_results):
        with open(args.routellm_results) as f:
            routellm_results = json.load(f)
        if "BERT" in routellm_results and "metrics" in routellm_results["BERT"]:
            bert_auc = routellm_results["BERT"]["metrics"]["roc_auc"]
            print(f"  RouteLLM BERT baseline (query-only): AUC={bert_auc:.3f}")

    for name in ["CATR-Context", "Feat-LR", "Feat-RF", "Feat-GB", "Feat-BERT"]:
        if name not in results:
            continue
        auc = results[name]["metrics"]["roc_auc"]
        f1 = results[name]["metrics"]["f1"]
        acc = results[name]["metrics"]["accuracy"]
        val_auc = results[name]["metrics"].get("val_auc", "—")
        if isinstance(val_auc, float):
            val_auc = f"{val_auc:.3f}"
        strat = results[name].get("stratified", {})
        first_auc = strat.get("first_turn", {}).get("auc", "—")
        later_auc = strat.get("later_turns", {}).get("auc", "—")
        if isinstance(first_auc, float):
            first_auc = f"{first_auc:.3f}"
        if isinstance(later_auc, float):
            later_auc = f"{later_auc:.3f}"
        delta = ""
        if routellm_results and "BERT" in routellm_results:
            b = routellm_results["BERT"]["metrics"]["roc_auc"]
            delta = f" (Δ={auc - b:+.3f})"
        print(f"  {name:20s}: AUC={auc:.3f}{delta}  F1={f1:.3f}  Acc={acc:.3f}  "
              f"ValAUC={val_auc}  First={first_auc}  Later={later_auc}")

    # ── Plot ──────────────────────────────────────────────────────────
    print("\nGenerating plots...")
    oracle_results = None
    if os.path.exists(args.oracle_results):
        with open(args.oracle_results) as f:
            oracle_results = json.load(f)

    plot_mmr_pareto(results, oracle_results, routellm_results, args.plots_dir)

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
