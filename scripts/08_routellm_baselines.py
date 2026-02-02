"""
Phase 8: RouteLLM Router Baselines

Implements three routers from RouteLLM (ICLR 2025) as baselines:
  1. BERT Router: fine-tuned bert-base-uncased, routes every turn (query-only)
  2. SW Router: similarity-weighted ranking using sentence embeddings (query-only)
  3. MF Router: matrix factorization with learned prompt/model embeddings (query-only)

Plus static variants that route entire conversation by first query only:
  4. Static-BERT: BERT on first query → route entire conversation
  5. Static-SW: SW on first query → route entire conversation

All routers use query-only input, faithful to the RouteLLM paper.
SW and MF use sentence-transformers (all-MiniLM-L6-v2) instead of OpenAI embeddings.

Output: plots/pareto_routellm.png, plots/pareto_all.png, data/routellm_results.json
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score


# ── Data Loading ──────────────────────────────────────────────────────────

def load_conversations(filepath):
    """Load sampled conversations into a dict keyed by hash."""
    convs = {}
    with open(filepath) as f:
        for line in f:
            obj = json.loads(line)
            convs[obj["conversation_hash"]] = obj["conversation"]
    return convs


def load_features(filepath):
    """Load features.jsonl to get turn metadata and labels."""
    entries = []
    with open(filepath) as f:
        for line in f:
            entries.append(json.loads(line))
    return entries


def prepare_data(conversations, entries, split):
    """Prepare query texts and labels for router training (query-only).

    Returns train/test DataFrames with columns:
      - query: current user query text
      - weak_score, strong_score, difficulty
      - label_t2, label_t3, label_t4
    """
    train_set = set(split["train"])
    test_set = set(split["test"])

    rows = []
    for e in entries:
        conv_hash = e["conversation_hash"]
        turn_idx = e["turn_idx"]

        if conv_hash not in conversations:
            continue

        conversation = conversations[conv_hash]
        user_msgs = [m for m in conversation if m["role"] == "user"]
        if turn_idx >= len(user_msgs):
            continue

        query = user_msgs[turn_idx]["content"]

        row = {
            "conversation_hash": conv_hash,
            "turn_idx": turn_idx,
            "query": query,
            "weak_score": e["weak_score"],
            "strong_score": e["strong_score"],
            "difficulty": e["difficulty"],
            "label_t2": e["label_t2"],
            "label_t3": e["label_t3"],
            "label_t4": e["label_t4"],
            "split": "train" if conv_hash in train_set else ("test" if conv_hash in test_set else None),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[df["split"].notna()]
    df_train = df[df["split"] == "train"].copy()
    df_test = df[df["split"] == "test"].copy()
    return df_train, df_test


# ── BERT Router ───────────────────────────────────────────────────────────

class QueryDataset(Dataset):
    """Simple dataset for query texts + binary labels."""
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class BERTRouter(nn.Module):
    """BERT-based binary classifier for routing decisions.

    Architecture: bert-base-uncased → [CLS] → Dropout(0.1) → Linear(768, 1)
    Freezes bottom freeze_layers layers + embeddings.
    """
    def __init__(self, model_name="bert-base-uncased", freeze_layers=8, dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size  # 768

        # Freeze embeddings
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        # Freeze bottom N layers
        for i in range(freeze_layers):
            for param in self.bert.encoder.layer[i].parameters():
                param.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits.squeeze(-1)


def train_bert_router(model, train_loader, val_loader, device, epochs=5, lr=2e-5,
                      weight_decay=0.01, patience=2):
    """Train BERT router with early stopping on validation AUC."""
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=weight_decay
    )
    criterion = nn.BCEWithLogitsLoss()

    # Linear warmup over first 10% of steps
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_steps)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_auc = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / max(n_batches, 1)

        # Validation
        val_auc, val_loss = evaluate_bert(model, val_loader, device, criterion)
        print(f"  Epoch {epoch+1}/{epochs}: train_loss={avg_train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1} (best AUC={best_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_auc


def evaluate_bert(model, loader, device, criterion=None):
    """Evaluate BERT model, return AUC and optional loss."""
    model.eval()
    all_probs = []
    all_labels = []
    total_loss = 0.0
    n_batches = 0

    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            total_loss += loss.item()
            n_batches += 1

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    if len(set(all_labels)) > 1:
        auc = roc_auc_score(all_labels, all_probs)
    else:
        auc = 0.0

    avg_loss = total_loss / max(n_batches, 1)
    return auc, avg_loss


def predict_bert(model, texts, tokenizer, device, max_length=128, batch_size=32):
    """Get P(strong) predictions for a list of texts."""
    model.eval()
    all_probs = []

    dataset = QueryDataset(texts, [0] * len(texts), tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)

    return np.array(all_probs)


# ── SW Router (Similarity-Weighted Ranking) ───────────────────────────────

class SWRouter:
    """Similarity-Weighted ranking router (RouteLLM style).

    Embeds all training queries with sentence-transformers, stores with labels.
    At inference: embed test query, compute cosine similarity to all training
    queries, use similarity-weighted average to predict P(strong wins).

    Adapted from RouteLLM: uses local sentence-transformers instead of OpenAI
    text-embedding-3-small.
    """
    def __init__(self, encoder, gamma=0.5):
        self.encoder = encoder
        self.gamma = gamma
        self.train_embeddings = None
        self.train_labels = None

    def fit(self, texts, labels):
        """Embed and store training data."""
        self.train_embeddings = self.encoder.encode(
            texts, show_progress_bar=True, batch_size=128, normalize_embeddings=True
        )
        self.train_labels = np.array(labels, dtype=np.float32)

    def predict_proba(self, texts, batch_size=128):
        """Compute P(strong wins) for each query using similarity-weighted average."""
        test_embeddings = self.encoder.encode(
            texts, show_progress_bar=True, batch_size=batch_size, normalize_embeddings=True
        )
        # Cosine similarity (already normalized)
        sims = test_embeddings @ self.train_embeddings.T  # (n_test, n_train)

        # Similarity-weighted prediction: weight = gamma^(1 - sim)
        # Higher similarity → higher weight
        weights = np.power(self.gamma, 1.0 - sims)
        weighted_labels = weights * self.train_labels[None, :]
        probs = weighted_labels.sum(axis=1) / weights.sum(axis=1)
        return np.clip(probs, 0, 1)


# ── MF Router (Matrix Factorization) ─────────────────────────────────────

class MFModel(nn.Module):
    """Matrix Factorization router model (RouteLLM style).

    Adapted from RouteLLM TextMF: uses pre-computed sentence-transformer
    embeddings instead of OpenAI API calls.

    Architecture:
      - prompt_proj: Linear(embed_dim, hidden_dim) projects text embedding
      - model_emb: Embedding(2, hidden_dim) for weak(0) and strong(1)
      - classifier: Linear(hidden_dim, 1) on element-wise product
      - P(strong wins) = sigmoid(logit_strong - logit_weak)
    """
    def __init__(self, embed_dim=384, hidden_dim=128):
        super().__init__()
        self.prompt_proj = nn.Linear(embed_dim, hidden_dim)
        self.model_emb = nn.Embedding(2, hidden_dim)  # 0=weak, 1=strong
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, text_emb):
        """Compute P(strong wins) for batch of text embeddings.

        Args:
            text_emb: (batch, embed_dim) pre-computed sentence embeddings
        Returns:
            logits: (batch,) raw logit for P(strong wins)
        """
        prompt_emb = self.prompt_proj(text_emb)  # (batch, hidden_dim)
        prompt_emb = torch.nn.functional.normalize(prompt_emb, dim=-1)

        # Get model embeddings
        weak_emb = self.model_emb(torch.zeros(text_emb.size(0), dtype=torch.long,
                                               device=text_emb.device))
        strong_emb = self.model_emb(torch.ones(text_emb.size(0), dtype=torch.long,
                                                device=text_emb.device))

        # Score for each model: classifier(prompt * model)
        score_weak = self.classifier(prompt_emb * weak_emb).squeeze(-1)
        score_strong = self.classifier(prompt_emb * strong_emb).squeeze(-1)

        # P(strong wins) = sigmoid(score_strong - score_weak)
        return score_strong - score_weak


class MFRouter:
    """Matrix Factorization router wrapper with train/predict interface."""

    def __init__(self, encoder, embed_dim=384, hidden_dim=128, device="cpu"):
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.model = None

    def fit(self, texts, labels, val_texts=None, val_labels=None,
            epochs=20, lr=1e-3, batch_size=256, patience=3):
        """Train MF model on pre-computed embeddings."""
        print("  Encoding training texts...")
        train_emb = self.encoder.encode(texts, show_progress_bar=True,
                                         batch_size=128, normalize_embeddings=True)
        train_emb = torch.tensor(train_emb, dtype=torch.float32)
        train_labels = torch.tensor(labels, dtype=torch.float32)

        val_emb = None
        if val_texts is not None and val_labels is not None:
            print("  Encoding validation texts...")
            val_emb = self.encoder.encode(val_texts, show_progress_bar=True,
                                           batch_size=128, normalize_embeddings=True)
            val_emb = torch.tensor(val_emb, dtype=torch.float32).to(self.device)
            val_lab = torch.tensor(val_labels, dtype=torch.float32).to(self.device)

        self.model = MFModel(embed_dim=self.embed_dim, hidden_dim=self.hidden_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = 0.0
        best_state = None
        no_improve = 0

        n = len(train_emb)
        for epoch in range(epochs):
            self.model.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            n_batches = 0

            for i in range(0, n, batch_size):
                idx = perm[i:i+batch_size]
                emb_batch = train_emb[idx].to(self.device)
                lab_batch = train_labels[idx].to(self.device)

                optimizer.zero_grad()
                logits = self.model(emb_batch)
                loss = criterion(logits, lab_batch)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)

            # Validation
            if val_emb is not None:
                self.model.eval()
                with torch.no_grad():
                    val_logits = self.model(val_emb)
                    val_probs = torch.sigmoid(val_logits).cpu().numpy()
                    val_labels_np = val_lab.cpu().numpy()
                    if len(set(val_labels_np)) > 1:
                        val_auc = roc_auc_score(val_labels_np, val_probs)
                    else:
                        val_auc = 0.0
                    val_loss = criterion(val_logits, val_lab).item()

                print(f"  Epoch {epoch+1}/{epochs}: train_loss={avg_loss:.4f} "
                      f"val_loss={val_loss:.4f} val_AUC={val_auc:.4f}")

                if val_auc > best_auc:
                    best_auc = val_auc
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"  Early stopping at epoch {epoch+1} (best AUC={best_auc:.4f})")
                        break
            else:
                print(f"  Epoch {epoch+1}/{epochs}: train_loss={avg_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return best_auc

    def predict_proba(self, texts, batch_size=256):
        """Compute P(strong wins) for each query."""
        emb = self.encoder.encode(texts, show_progress_bar=True,
                                   batch_size=128, normalize_embeddings=True)
        emb = torch.tensor(emb, dtype=torch.float32)

        self.model.eval()
        all_probs = []
        with torch.no_grad():
            for i in range(0, len(emb), batch_size):
                batch = emb[i:i+batch_size].to(self.device)
                logits = self.model(batch)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.extend(probs)

        return np.array(all_probs)


# ── Evaluation ────────────────────────────────────────────────────────────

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


# ── Static Router (route once by first query) ────────────────────────────

def static_router_pareto(probs_func, df_test, n_thresholds=50):
    """Route entire conversation based on first query only.

    probs_func: callable(list[str]) -> np.array of P(strong) predictions
    """
    first_turns = df_test[df_test["turn_idx"] == 0].copy()
    if len(first_turns) == 0:
        print("  WARNING: No turn_idx=0 found in test set")
        return []

    first_queries = first_turns["query"].tolist()
    first_probs = probs_func(first_queries)

    # Build mapping: conversation_hash -> P(strong) from first turn
    conv_prob = dict(zip(first_turns["conversation_hash"].values, first_probs))

    test_hashes = df_test["conversation_hash"].values
    test_weak = df_test["weak_score"].values
    test_strong = df_test["strong_score"].values

    turn_probs = np.array([conv_prob.get(h, 0.5) for h in test_hashes])

    points = []
    for thresh in np.linspace(0, 1, n_thresholds):
        use_strong = turn_probs >= thresh
        cost = float(use_strong.mean())
        quality = float(np.where(use_strong, test_strong, test_weak).mean())
        points.append((cost, quality))

    return points


# ── Plotting ──────────────────────────────────────────────────────────────

def plot_routellm_pareto(results, output_dir):
    """Plot Pareto curves for all RouteLLM routers."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 7))

    colors = {
        "BERT": "#e377c2",
        "SW": "#2ca02c",
        "MF": "#ff7f0e",
        "Static-BERT": "#8c564b",
        "Static-SW": "#17becf",
    }
    linestyles = {
        "BERT": "-",
        "SW": "-",
        "MF": "-",
        "Static-BERT": ":",
        "Static-SW": ":",
    }

    for key, val in sorted(results.items()):
        points = val["pareto"]
        if not points:
            continue
        costs, quals = zip(*points)

        color = colors.get(key, "gray")
        ls = linestyles.get(key, "-")

        if "metrics" in val and "roc_auc" in val["metrics"]:
            auc = val["metrics"]["roc_auc"]
            label = f"{key} (AUC={auc:.3f})"
        else:
            label = key

        ax.plot(costs, quals, color=color, linestyle=ls, lw=2, label=label)

    ax.set_xlabel("Cost (Fraction Strong)", fontsize=13)
    ax.set_ylabel("Average Quality Score", fontsize=13)
    ax.set_title("RouteLLM Router Pareto Curves", fontsize=14)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(f"{output_dir}/pareto_routellm.{ext}", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved pareto_routellm.png/pdf")


def plot_all_pareto(oracle_results, routellm_results, output_dir):
    """Combined Pareto plot: oracle + all RouteLLM routers."""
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

    # RouteLLM routers
    router_colors = {
        "BERT": "#e377c2",
        "SW": "#2ca02c",
        "MF": "#ff7f0e",
        "Static-BERT": "#8c564b",
        "Static-SW": "#17becf",
    }
    router_styles = {
        "BERT": "-",
        "SW": "-",
        "MF": "-",
        "Static-BERT": ":",
        "Static-SW": ":",
    }
    for key, val in sorted(routellm_results.items()):
        points = val["pareto"]
        if not points:
            continue
        costs, quals = zip(*points)
        color = router_colors.get(key, "gray")
        ls = router_styles.get(key, "-")

        if "metrics" in val and "roc_auc" in val["metrics"]:
            auc = val["metrics"]["roc_auc"]
            label = f"RouteLLM-{key} (AUC={auc:.3f})"
        else:
            label = f"RouteLLM-{key}"

        ax.plot(costs, quals, color=color, linestyle=ls, lw=2, label=label)

    ax.set_xlabel("Cost (Fraction of Turns Using Strong Model)", fontsize=13)
    ax.set_ylabel("Average Quality Score", fontsize=13)
    ax.set_title("Combined Pareto: Oracle vs RouteLLM Routers", fontsize=14)
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    for ext in ['png', 'pdf']:
        plt.savefig(f"{output_dir}/pareto_all.{ext}", dpi=200, bbox_inches='tight')
    plt.close()
    print(f"Saved pareto_all.png/pdf")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations", default="data/sampled_conversations.jsonl")
    parser.add_argument("--features", default="data/features.jsonl")
    parser.add_argument("--split", default="data/train_test_split.json")
    parser.add_argument("--oracle-results", default="data/oracle_baselines.json")
    parser.add_argument("--plots-dir", default="plots")
    parser.add_argument("--output", default="data/routellm_results.json")
    parser.add_argument("--label-threshold", type=int, default=3,
        help="Difficulty threshold for labels (2, 3, or 4)")
    # BERT args
    parser.add_argument("--bert-model", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--freeze-layers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--save-model", default=None,
        help="Path to save trained BERT model (optional)")
    # SW args
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2",
        help="Sentence-transformers model for SW and MF routers")
    parser.add_argument("--gamma", type=float, default=0.5,
        help="SW router similarity scaling parameter")
    # MF args
    parser.add_argument("--mf-hidden-dim", type=int, default=128)
    parser.add_argument("--mf-epochs", type=int, default=20)
    parser.add_argument("--mf-lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(args.plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load data
    print("Loading conversations...")
    conversations = load_conversations(args.conversations)
    print(f"  {len(conversations)} conversations")

    print("Loading features (for labels and metadata)...")
    entries = load_features(args.features)
    print(f"  {len(entries)} turns")

    print("Loading train/test split...")
    with open(args.split) as f:
        split = json.load(f)

    print("Preparing data...")
    df_train, df_test = prepare_data(conversations, entries, split)
    print(f"  Train: {len(df_train)} turns, Test: {len(df_test)} turns")

    label_col = f"label_t{args.label_threshold}"
    train_labels = df_train[label_col].values
    test_labels = df_test[label_col].values
    test_weak = df_test["weak_score"].values
    test_strong = df_test["strong_score"].values

    print(f"  Label threshold: t{args.label_threshold} "
          f"(train pos: {train_labels.mean():.1%}, test pos: {test_labels.mean():.1%})")

    # Train/val split (90/10 by conversation for early stopping)
    train_convs = list(set(df_train["conversation_hash"].values))
    rng = np.random.RandomState(42)
    rng.shuffle(train_convs)
    val_size = max(1, int(len(train_convs) * 0.1))
    val_convs = set(train_convs[:val_size])

    df_val = df_train[df_train["conversation_hash"].isin(val_convs)].copy()
    df_train_actual = df_train[~df_train["conversation_hash"].isin(val_convs)].copy()
    print(f"  Train (actual): {len(df_train_actual)} turns, Val: {len(df_val)} turns")

    results = {}

    # ── Load sentence-transformers encoder (shared by SW and MF) ─────
    print(f"\nLoading sentence-transformer: {args.embedding_model}...")
    st_encoder = SentenceTransformer(args.embedding_model)
    embed_dim = st_encoder.get_sentence_embedding_dimension()
    print(f"  Embedding dimension: {embed_dim}")

    # ── SW Router ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"SW Router (similarity-weighted, gamma={args.gamma})")
    print(f"{'='*60}")

    sw_router = SWRouter(encoder=st_encoder, gamma=args.gamma)
    sw_router.fit(
        df_train_actual["query"].tolist(),
        df_train_actual[label_col].values.tolist()
    )
    sw_probs = sw_router.predict_proba(df_test["query"].tolist())
    pareto, metrics = evaluate_router("SW", sw_probs, test_labels, test_weak, test_strong)
    results["SW"] = {"pareto": pareto, "metrics": metrics}

    # Static-SW
    print(f"\n{'='*60}")
    print("Static-SW (route entire conversation by first query)...")
    print(f"{'='*60}")
    static_sw_pareto = static_router_pareto(
        lambda texts: sw_router.predict_proba(texts), df_test
    )
    if static_sw_pareto:
        results["Static-SW"] = {"pareto": static_sw_pareto}
        costs_s, quals_s = zip(*static_sw_pareto)
        print(f"  Static-SW: cost range [{min(costs_s):.3f}, {max(costs_s):.3f}], "
              f"quality range [{min(quals_s):.2f}, {max(quals_s):.2f}]")

    # ── MF Router ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"MF Router (matrix factorization, hidden_dim={args.mf_hidden_dim})")
    print(f"{'='*60}")

    mf_router = MFRouter(
        encoder=st_encoder,
        embed_dim=embed_dim,
        hidden_dim=args.mf_hidden_dim,
        device=device,
    )
    mf_best_auc = mf_router.fit(
        df_train_actual["query"].tolist(),
        df_train_actual[label_col].values.tolist(),
        val_texts=df_val["query"].tolist(),
        val_labels=df_val[label_col].values.tolist(),
        epochs=args.mf_epochs,
        lr=args.mf_lr,
        patience=3,
    )
    print(f"  Best validation AUC: {mf_best_auc:.4f}")

    mf_probs = mf_router.predict_proba(df_test["query"].tolist())
    pareto, metrics = evaluate_router("MF", mf_probs, test_labels, test_weak, test_strong)
    results["MF"] = {"pareto": pareto, "metrics": metrics}

    # ── BERT Router Training ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Training BERT Router ({args.bert_model}, freeze_layers={args.freeze_layers})")
    print(f"{'='*60}")

    tokenizer = BertTokenizer.from_pretrained(args.bert_model)
    bert_model = BERTRouter(
        model_name=args.bert_model,
        freeze_layers=args.freeze_layers,
        dropout=0.1,
    ).to(device)

    trainable = sum(p.numel() for p in bert_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in bert_model.parameters())
    print(f"  Parameters: {trainable:,} trainable / {total:,} total")

    train_dataset = QueryDataset(
        df_train_actual["query"].tolist(),
        df_train_actual[label_col].values.tolist(),
        tokenizer, max_length=args.max_length
    )
    val_dataset = QueryDataset(
        df_val["query"].tolist(),
        df_val[label_col].values.tolist(),
        tokenizer, max_length=args.max_length
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"  Training: {len(train_loader)} batches/epoch, {args.epochs} epochs")
    best_auc = train_bert_router(
        bert_model, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, patience=args.patience
    )
    print(f"  Best validation AUC: {best_auc:.4f}")

    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
        torch.save(bert_model.state_dict(), args.save_model)
        print(f"  Model saved to {args.save_model}")

    # BERT Per-Turn Evaluation
    print(f"\n{'='*60}")
    print("Evaluating BERT Router (per-turn routing)...")
    print(f"{'='*60}")

    bert_probs = predict_bert(
        bert_model, df_test["query"].tolist(), tokenizer, device,
        max_length=args.max_length, batch_size=args.batch_size
    )
    pareto, metrics = evaluate_router("BERT", bert_probs, test_labels, test_weak, test_strong)
    results["BERT"] = {"pareto": pareto, "metrics": metrics}

    # Static-BERT
    print(f"\n{'='*60}")
    print("Static-BERT (route entire conversation by first query)...")
    print(f"{'='*60}")

    static_bert_pareto_pts = static_router_pareto(
        lambda texts: predict_bert(bert_model, texts, tokenizer, device,
                                   max_length=args.max_length, batch_size=args.batch_size),
        df_test
    )
    if static_bert_pareto_pts:
        results["Static-BERT"] = {"pareto": static_bert_pareto_pts}
        costs_s, quals_s = zip(*static_bert_pareto_pts)
        print(f"  Static-BERT: cost range [{min(costs_s):.3f}, {max(costs_s):.3f}], "
              f"quality range [{min(quals_s):.2f}, {max(quals_s):.2f}]")

    # ── Summary ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("ROUTELLM BASELINE RESULTS")
    print(f"{'='*60}")
    for key, val in sorted(results.items()):
        if "metrics" in val:
            m = val["metrics"]
            print(f"  {key:<25s}: AUC={m['roc_auc']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f}")
        else:
            print(f"  {key:<25s}: (Pareto curve only, no per-turn metrics)")

    # Plot RouteLLM curves
    print("\nGenerating plots...")
    plot_routellm_pareto(results, args.plots_dir)

    # Combined plot
    oracle_results = None
    if os.path.exists(args.oracle_results):
        with open(args.oracle_results) as f:
            oracle_results = json.load(f)

    plot_all_pareto(oracle_results, results, args.plots_dir)

    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
