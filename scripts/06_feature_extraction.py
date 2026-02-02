"""
Phase 6: Feature Extraction for Router Training

Extracts per-turn features from conversation text for training heuristic
and neural routers. The router only sees the user query + conversation
history (not model responses), since routing decisions happen BEFORE
generating a response.

Output: data/features.jsonl + data/train_test_split.json
"""

import argparse
import json
import re
import os
import numpy as np


PRONOUN_REFS = {'this', 'that', 'it', 'its', 'these', 'those', 'them', 'they',
                'he', 'she', 'his', 'her', 'their'}
CONTINUATION_MARKERS = {'also', 'additionally', 'moreover', 'another', 'more',
                        'furthermore', 'besides', 'next', 'then', 'continue',
                        'continuing', 'again'}
CORRECTION_MARKERS = {'instead', 'actually', 'rather', 'but', 'however',
                      'though', 'although', 'yet', 'no', 'wrong', 'incorrect'}
ELABORATION_MARKERS = {'explain', 'elaborate', 'detail', 'clarify', 'expand'}

CODE_PATTERNS = re.compile(
    r'```|`[^`]+`|def\s+\w+|class\s+\w+|import\s+\w+|from\s+\w+\s+import|'
    r'function\s+\w+|const\s+\w+|let\s+\w+|var\s+\w+|<html|<div|SELECT\s+'
    r'|CREATE\s+TABLE|console\.log|print\(|System\.out|#include',
    re.IGNORECASE
)

MATH_PATTERNS = re.compile(
    r'\\frac|\\sum|\\int|\\sqrt|\\alpha|\\beta|'
    r'\$[^$]+\$|\\begin\{|\\end\{|'
    r'equation|formula|derivative|integral|matrix|theorem|proof|lemma',
    re.IGNORECASE
)

URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')


def extract_query_features(query):
    words = query.split()
    n_words = len(words)
    n_chars = len(query)
    sentences = [s.strip() for s in re.split(r'[.!?]+', query) if s.strip()]
    return {
        "query_len_chars": n_chars,
        "query_len_words": n_words,
        "query_len_sentences": len(sentences),
        "has_question_mark": int('?' in query),
        "question_mark_count": query.count('?'),
        "has_code": int(bool(CODE_PATTERNS.search(query))),
        "has_math": int(bool(MATH_PATTERNS.search(query))),
        "has_url": int(bool(URL_PATTERN.search(query))),
        "avg_word_length": float(np.mean([len(w) for w in words])) if words else 0.0,
        "uppercase_ratio": sum(1 for c in query if c.isupper()) / max(n_chars, 1),
        "special_char_ratio": sum(1 for c in query if not c.isalnum() and not c.isspace()) / max(n_chars, 1),
        "newline_count": query.count('\n'),
    }


def extract_context_features(conversation, turn_idx):
    prior_messages = conversation[:2 * turn_idx]
    user_msgs = [m for m in prior_messages if m["role"] == "user"]
    asst_msgs = [m for m in prior_messages if m["role"] == "assistant"]
    total_turns_in_conv = len([m for m in conversation if m["role"] == "user"])
    return {
        "num_prior_turns": turn_idx,
        "total_prior_context_chars": sum(len(m.get("content", "")) for m in prior_messages),
        "avg_prior_query_len": float(np.mean([len(m["content"]) for m in user_msgs])) if user_msgs else 0.0,
        "avg_prior_response_len": float(np.mean([len(m["content"]) for m in asst_msgs])) if asst_msgs else 0.0,
        "is_first_turn": int(turn_idx == 0),
        "turn_position_ratio": turn_idx / max(total_turns_in_conv - 1, 1),
    }


def extract_dependency_features(query, conversation, turn_idx):
    query_lower = query.lower()
    query_words = set(query_lower.split())

    ref_words = query_words & (PRONOUN_REFS | CONTINUATION_MARKERS)
    ref_ratio = len(ref_words) / max(len(query_words), 1)

    overlap_prev_query = 0.0
    overlap_prev_response = 0.0
    if turn_idx > 0:
        prev_user_idx = 2 * (turn_idx - 1)
        if prev_user_idx < len(conversation):
            prev_q = set(conversation[prev_user_idx]["content"].lower().split())
            if query_words and prev_q:
                overlap_prev_query = len(query_words & prev_q) / len(query_words | prev_q)
        prev_asst_idx = 2 * (turn_idx - 1) + 1
        if prev_asst_idx < len(conversation):
            prev_r = set(conversation[prev_asst_idx]["content"].lower().split())
            if query_words and prev_r:
                overlap_prev_response = len(query_words & prev_r) / len(query_words | prev_r)

    return {
        "has_pronoun_reference": int(bool(query_words & PRONOUN_REFS)),
        "has_continuation_marker": int(any(m in query_lower for m in CONTINUATION_MARKERS)),
        "has_correction_marker": int(any(m in query_lower for m in CORRECTION_MARKERS)),
        "has_elaboration_request": int(any(m in query_lower for m in ELABORATION_MARKERS)),
        "self_contained_score": 1.0 - min(ref_ratio * 3, 1.0),
        "word_overlap_prev_query": overlap_prev_query,
        "word_overlap_prev_response": overlap_prev_response,
        "is_short_query": int(len(query.split()) < 5),
    }


def load_conversations(filepath):
    convs = {}
    with open(filepath) as f:
        for line in f:
            d = json.loads(line)
            convs[d["conversation_hash"]] = d["conversation"]
    return convs


def load_individual_scores(filepath):
    scores = {}
    with open(filepath) as f:
        for line in f:
            d = json.loads(line)
            key = (d["conversation_hash"], d["turn_idx"])
            scores[key] = {
                "weak_score": d["weak_judgment"]["score"],
                "strong_score": d["strong_judgment"]["score"],
                "difficulty": d.get("difficulty_indicator",
                    d["strong_judgment"]["score"] - d["weak_judgment"]["score"]),
            }
    return scores


def create_train_test_split(conv_hashes, test_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    hashes = sorted(list(conv_hashes))
    rng.shuffle(hashes)
    n_test = int(len(hashes) * test_fraction)
    return {"train": list(hashes[n_test:]), "test": list(hashes[:n_test])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conversations",
        default="/blue/qi855292.ucf/ji757406.ucf/mmr_results/sampled_conversations.jsonl")
    parser.add_argument("--scores",
        default="/blue/qi855292.ucf/ji757406.ucf/mmr_results/judge_scores_individual.jsonl")
    parser.add_argument("--output", default="data/features.jsonl")
    parser.add_argument("--split-output", default="data/train_test_split.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    print("Loading conversations...")
    convs = load_conversations(args.conversations)
    print(f"  Loaded {len(convs)} conversations")

    print("Loading judge scores...")
    scores = load_individual_scores(args.scores)
    print(f"  Loaded {len(scores)} turn scores")

    print("Extracting features...")
    entries = []
    missing = 0
    for (conv_hash, turn_idx), score_info in sorted(scores.items()):
        if conv_hash not in convs:
            missing += 1
            continue
        conversation = convs[conv_hash]
        user_msgs = [m for m in conversation if m["role"] == "user"]
        if turn_idx >= len(user_msgs):
            missing += 1
            continue
        query = user_msgs[turn_idx]["content"]

        features = {}
        features.update(extract_query_features(query))
        features.update(extract_context_features(conversation, turn_idx))
        features.update(extract_dependency_features(query, conversation, turn_idx))

        entries.append({
            "conversation_hash": conv_hash,
            "turn_idx": turn_idx,
            "features": features,
            "weak_score": score_info["weak_score"],
            "strong_score": score_info["strong_score"],
            "difficulty": score_info["difficulty"],
            "label_t2": int(score_info["difficulty"] >= 2),
            "label_t3": int(score_info["difficulty"] >= 3),
            "label_t4": int(score_info["difficulty"] >= 4),
        })

    print(f"  Extracted features for {len(entries)} turns ({missing} missing)")

    with open(args.output, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry) + '\n')
    print(f"  Saved to {args.output}")

    conv_hashes = sorted(set(e["conversation_hash"] for e in entries))
    split = create_train_test_split(conv_hashes)
    with open(args.split_output, 'w') as f:
        json.dump(split, f, indent=2)

    train_set, test_set = set(split["train"]), set(split["test"])
    n_train = sum(1 for e in entries if e["conversation_hash"] in train_set)
    n_test = sum(1 for e in entries if e["conversation_hash"] in test_set)
    print(f"  Split: {len(split['train'])}/{len(split['test'])} convs, {n_train}/{n_test} turns")

    for t in [2, 3, 4]:
        pos = sum(1 for e in entries if e[f"label_t{t}"] == 1)
        print(f"  Label t{t}: {pos}/{len(entries)} positive ({pos/len(entries)*100:.1f}%)")


if __name__ == "__main__":
    main()
