# Motivation Experiment Plan: Multi-Turn LLM Routing

## 1. Overview

### Research Goal

Provide empirical evidence for two claims in the **Motivation Section**:

1. **Claim 1**: In multi-turn LLM conversations, query difficulty varies significantly across turns within the same conversation.
2. **Claim 2**: Using a single LLM (either always-strong or always-weak) for all turns is suboptimal — routing can achieve near-strong quality at lower cost.

### Methodology

- **Judge Model**: `Qwen3-80B-Instruct` (LLM-as-Judge, 1–10 scoring, following MT Bench protocol)
- **Difficulty Definition**: `difficulty(turn) = score_strong(turn) - score_weak(turn)`
  - Gap large → weak model insufficient → hard turn
  - Gap small → weak model adequate → easy turn

---

## 2. Dataset

### 2.1 Source: WildChat (Primary)

- **Paper**: [WildChat: 1M ChatGPT Interaction Logs in the Wild](https://arxiv.org/abs/2405.01470)
- **HuggingFace**: `allenai/WildChat-1M`
- **Scale**: 1M conversations, 68 languages
- **Avg turns**: 2.52 (need to filter)

### 2.2 Source: ShareChat (Supplementary)

- **Paper**: [https://arxiv.org/abs/2512.17843](https://arxiv.org/abs/2512.17843)
- **HuggingFace**: `tucnguyen/ShareChat`
- **Scale**: 142K conversations, 660K turns
- **Avg turns**: 4.62 (better for multi-turn)

### 2.3 Filtering Criteria

```python
FILTER_CONFIG = {
    "min_turns": 3,            # At least 3 turns (user-assistant pairs)
    "max_turns": 15,           # Cap to avoid extremely long conversations
    "language": "en",          # English only (for judge consistency)
    "min_query_length": 10,    # Filter out trivial queries like "ok" "thanks"
    "max_query_length": 2000,  # Filter out extremely long pastes
    "sample_size": 500,        # Number of conversations to sample
}
```

### 2.4 Data Collection Script Outline

```python
# Step 1: Load dataset
from datasets import load_dataset
dataset = load_dataset("allenai/WildChat-1M")

# Step 2: Filter multi-turn English conversations
filtered = []
for conv in dataset:
    turns = conv["conversation"]  # list of {role, content}
    user_turns = [t for t in turns if t["role"] == "user"]
    
    if len(user_turns) < FILTER_CONFIG["min_turns"]:
        continue
    if len(user_turns) > FILTER_CONFIG["max_turns"]:
        continue
    if conv.get("language") != "en":
        continue
    
    # Check query length
    valid = all(
        FILTER_CONFIG["min_query_length"] <= len(t["content"]) <= FILTER_CONFIG["max_query_length"]
        for t in user_turns
    )
    if valid:
        filtered.append(conv)

# Step 3: Random sample
import random
random.seed(42)
sampled = random.sample(filtered, min(FILTER_CONFIG["sample_size"], len(filtered)))

# Step 4: Save
# Output: sampled_conversations.jsonl
```

---

## 3. Model Configuration

### 3.1 Strong Model

| Option | Model | Access |
|--------|-------|--------|
| A (Recommended) | `Qwen3-72B-Instruct` | API / vLLM |
| B | `GPT-4o` | OpenAI API |
| C | `Llama-3.1-70B-Instruct` | API / vLLM |

### 3.2 Weak Model

| Option | Model | Access |
|--------|-------|--------|
| A (Recommended) | `Qwen3-8B-Instruct` | API / vLLM |
| B | `GPT-4o-mini` | OpenAI API |
| C | `Llama-3.1-8B-Instruct` | API / vLLM |

### 3.3 Judge Model

| Model | Notes |
|-------|-------|
| `Qwen3-80B-Instruct` | Primary judge. Not from the same family as strong/weak if using Qwen 72B/8B — see note below. |

> **Important**: If using Qwen3-72B / Qwen3-8B as strong/weak pair, be aware of potential same-family bias. Mitigation options:
> 1. Use a different family for judge (e.g., GPT-4o or Claude as judge)
> 2. Use a different family for strong/weak (e.g., Llama-3.1-70B / 8B)
> 3. Run ablation with two different judges to verify consistency
>
> **Recommended Combo**: Strong=`Llama-3.1-70B-Instruct`, Weak=`Llama-3.1-8B-Instruct`, Judge=`Qwen3-80B-Instruct`

---

## 4. Experiment Design

### 4.1 Step 1: Generate Responses

For each conversation, at each turn, generate responses from both strong and weak models.

```python
results = []

for conv_idx, conv in enumerate(sampled_conversations):
    turns = parse_turns(conv)  # List of (user_query, assistant_response)
    
    conv_result = {
        "conv_id": conv_idx,
        "num_turns": len(turns),
        "turns": []
    }
    
    for turn_idx, (user_query, _) in enumerate(turns):
        # Build context: all previous turns
        context = build_context(turns[:turn_idx])
        
        # Format input for both models
        messages = []
        for prev_user, prev_asst in turns[:turn_idx]:
            messages.append({"role": "user", "content": prev_user})
            messages.append({"role": "assistant", "content": prev_asst})
        messages.append({"role": "user", "content": user_query})
        
        # Generate responses
        resp_strong = strong_model.chat(messages, temperature=0)
        resp_weak = weak_model.chat(messages, temperature=0)
        
        conv_result["turns"].append({
            "turn_idx": turn_idx,
            "user_query": user_query,
            "context_length": count_tokens(context),
            "resp_strong": resp_strong,
            "resp_weak": resp_weak,
        })
    
    results.append(conv_result)

# Save: responses.jsonl
```

### 4.2 Step 2: LLM Judge Scoring

Use `Qwen3-80B-Instruct` to score each response independently on a 1–10 scale.

#### Judge Prompt Template

```python
JUDGE_PROMPT = """You are an expert evaluator of AI assistant responses. 
Please rate the quality of the following response on a scale of 1 to 10.

## Evaluation Criteria
- **Helpfulness** (1-10): Does the response address the user's query effectively?
- **Accuracy** (1-10): Is the information provided correct and reliable?
- **Coherence** (1-10): Is the response well-organized and easy to follow?
- **Completeness** (1-10): Does the response cover all aspects of the query?

## Conversation Context
{context}

## Current User Query
{query}

## Response to Evaluate
{response}

## Instructions
Consider the conversation context when evaluating. A good response should be 
contextually appropriate given the prior conversation history.

Please provide your evaluation in the following JSON format only:
```json
{{
    "helpfulness": <score>,
    "accuracy": <score>,
    "coherence": <score>,
    "completeness": <score>,
    "overall": <score>,
    "brief_justification": "<one sentence>"
}}
```

Your evaluation:"""
```

#### Scoring Script Outline

```python
for conv in results:
    for turn in conv["turns"]:
        context_str = format_context(conv, turn["turn_idx"])
        query = turn["user_query"]
        
        # Score strong model response
        prompt_strong = JUDGE_PROMPT.format(
            context=context_str,
            query=query,
            response=turn["resp_strong"]
        )
        turn["score_strong"] = parse_score(judge_model.chat(prompt_strong))
        
        # Score weak model response
        prompt_weak = JUDGE_PROMPT.format(
            context=context_str,
            query=query,
            response=turn["resp_weak"]
        )
        turn["score_weak"] = parse_score(judge_model.chat(prompt_weak))
        
        # Compute quality gap (= difficulty)
        turn["quality_gap"] = turn["score_strong"]["overall"] - turn["score_weak"]["overall"]

# Save: scored_results.jsonl
```

> **De-biasing**: To mitigate position bias, optionally score each response twice (swap order) and average. For the motivation section, single scoring is usually sufficient.

---

## 5. Analysis & Figures

### 5.1 Claim 1: Difficulty Varies Across Turns

#### Figure 1a: Distribution of Quality Gap (All Turns)

```python
import matplotlib.pyplot as plt
import numpy as np

all_gaps = [turn["quality_gap"] for conv in results for turn in conv["turns"]]

plt.figure(figsize=(8, 5))
plt.hist(all_gaps, bins=30, edgecolor='black', alpha=0.7)
plt.xlabel("Quality Gap (Strong Score - Weak Score)", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.title("Distribution of Turn-Level Quality Gap", fontsize=14)
plt.axvline(x=0, color='red', linestyle='--', label='Gap = 0 (weak ≈ strong)')
plt.legend()
plt.savefig("fig1a_quality_gap_distribution.pdf", bbox_inches='tight')
```

**Expected**: Spread distribution (not concentrated at one point) → difficulty varies.

**Key Statistics to Report**:
- Mean gap, Std gap
- % of turns with gap ≤ 1 (easy, weak is fine)
- % of turns with gap ≥ 3 (hard, need strong model)

#### Figure 1b: Intra-Conversation Gap Variance

```python
conv_stds = []
for conv in results:
    gaps = [turn["quality_gap"] for turn in conv["turns"]]
    if len(gaps) >= 2:
        conv_stds.append(np.std(gaps))

plt.figure(figsize=(8, 5))
plt.hist(conv_stds, bins=25, edgecolor='black', alpha=0.7)
plt.xlabel("Std Dev of Quality Gap within Conversation", fontsize=12)
plt.ylabel("Number of Conversations", fontsize=12)
plt.title("Intra-Conversation Difficulty Variance", fontsize=14)
plt.savefig("fig1b_intra_conv_variance.pdf", bbox_inches='tight')

pct_high_var = sum(1 for s in conv_stds if s > 1.0) / len(conv_stds) * 100
print(f"{pct_high_var:.1f}% of conversations have std(gap) > 1.0")
```

**Expected**: Majority of conversations have non-trivial variance → difficulty changes within conversations.

#### Figure 1c: Example Conversation Trajectories (Case Study)

```python
# Pick 4-6 representative conversations
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for idx, conv in enumerate(selected_convs):
    ax = axes[idx // 3][idx % 3]
    gaps = [turn["quality_gap"] for turn in conv["turns"]]
    turns = range(1, len(gaps) + 1)
    ax.plot(turns, gaps, 'o-', linewidth=2, markersize=8)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Turn")
    ax.set_ylabel("Quality Gap")
    ax.set_title(f"Conversation {idx+1}")
    ax.set_ylim(-2, 8)

plt.tight_layout()
plt.savefig("fig1c_example_trajectories.pdf", bbox_inches='tight')
```

#### Table 1: Turn-to-Turn Difficulty Change Statistics

```python
changes = []
for conv in results:
    gaps = [turn["quality_gap"] for turn in conv["turns"]]
    for i in range(1, len(gaps)):
        changes.append(abs(gaps[i] - gaps[i-1]))

stats = {
    "Mean |Δgap|": np.mean(changes),
    "Median |Δgap|": np.median(changes),
    "% with |Δgap| > 1": sum(1 for c in changes if c > 1) / len(changes) * 100,
    "% with |Δgap| > 2": sum(1 for c in changes if c > 2) / len(changes) * 100,
    "% convs with any difficulty shift": ...,  # % of convs where max_gap - min_gap > 2
}
```

| Statistic | Value |
|-----------|-------|
| Mean \|Δgap\| between consecutive turns | X.XX |
| Median \|Δgap\| | X.XX |
| % of consecutive turns with \|Δgap\| > 1 | XX% |
| % of consecutive turns with \|Δgap\| > 2 | XX% |
| % of conversations with at least one significant difficulty shift | XX% |

---

### 5.2 Claim 2: Single-LLM is Suboptimal

#### Figure 2a: Overall Quality Comparison (Three Strategies)

```python
# Three strategies
always_weak_scores = [turn["score_weak"]["overall"] for conv in results for turn in conv["turns"]]
always_strong_scores = [turn["score_strong"]["overall"] for conv in results for turn in conv["turns"]]
oracle_scores = [max(turn["score_strong"]["overall"], turn["score_weak"]["overall"]) 
                 for conv in results for turn in conv["turns"]]

strategies = ['Always-Weak', 'Always-Strong', 'Oracle Routing']
means = [np.mean(always_weak_scores), np.mean(always_strong_scores), np.mean(oracle_scores)]

plt.figure(figsize=(8, 5))
bars = plt.bar(strategies, means, color=['#ff7f0e', '#1f77b4', '#2ca02c'], edgecolor='black')
plt.ylabel("Average Quality Score (1-10)", fontsize=12)
plt.title("Response Quality: Single-Model vs Oracle Routing", fontsize=14)
for bar, mean in zip(bars, means):
    plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
             f'{mean:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.ylim(0, 10)
plt.savefig("fig2a_strategy_comparison.pdf", bbox_inches='tight')
```

#### Figure 2b: Quality by Difficulty Level (Key Figure)

```python
# Split turns into easy / medium / hard
easy_turns = [t for conv in results for t in conv["turns"] if t["quality_gap"] <= 1]
medium_turns = [t for conv in results for t in conv["turns"] if 1 < t["quality_gap"] <= 3]
hard_turns = [t for conv in results for t in conv["turns"] if t["quality_gap"] > 3]

# For each group, compute average scores
groups = {
    "Easy\n(gap ≤ 1)": easy_turns,
    "Medium\n(1 < gap ≤ 3)": medium_turns, 
    "Hard\n(gap > 3)": hard_turns,
}

# Grouped bar chart: weak vs strong vs oracle for each difficulty level
# ...
plt.savefig("fig2b_quality_by_difficulty.pdf", bbox_inches='tight')
```

**Expected Result**:
- Easy turns: weak ≈ strong (no need for routing)
- Hard turns: weak << strong (must route to strong)
- This is the **key insight** that motivates routing

#### Figure 2c: Cost-Quality Tradeoff

```python
# Assuming cost: strong = 10x weak
COST_STRONG = 10  # relative units per turn
COST_WEAK = 1

# Always-Weak: cost = N * 1, quality = mean(weak_scores)
# Always-Strong: cost = N * 10, quality = mean(strong_scores)
# Oracle: cost = n_strong * 10 + n_weak * 1, quality = mean(oracle_scores)

n_total = len(all_turns)
n_oracle_strong = sum(1 for t in all_turns if t["score_strong"]["overall"] > t["score_weak"]["overall"])
n_oracle_weak = n_total - n_oracle_strong

cost_weak = n_total * COST_WEAK
cost_strong = n_total * COST_STRONG
cost_oracle = n_oracle_strong * COST_STRONG + n_oracle_weak * COST_WEAK

# Compute cost savings
print(f"Oracle routes {n_oracle_strong/n_total*100:.1f}% to strong model")
print(f"Oracle cost: {cost_oracle/cost_strong*100:.1f}% of always-strong")
print(f"Oracle quality: {np.mean(oracle_scores)/np.mean(always_strong_scores)*100:.1f}% of always-strong")
```

| Strategy | Avg Quality | Relative Cost | Quality/Cost Ratio |
|----------|------------|---------------|-------------------|
| Always-Weak | X.XX | 1.0x | X.XX |
| Always-Strong | X.XX | 10.0x | X.XX |
| Oracle Routing | X.XX | ~Y.Yx | X.XX |

---

## 6. Implementation Checklist

### Phase 1: Data Collection (~1 day)
- [ ] Download WildChat dataset from HuggingFace
- [ ] Filter: English, ≥3 turns, query length constraints
- [ ] Sample 500 conversations
- [ ] Verify data quality: spot-check 20 conversations manually
- [ ] Save as `sampled_conversations.jsonl`

### Phase 2: Response Generation (~2-3 days)
- [ ] Set up strong model API (Llama-3.1-70B or Qwen3-72B)
- [ ] Set up weak model API (Llama-3.1-8B or Qwen3-8B)
- [ ] Generate responses for all turns with full conversation context
- [ ] Implement retry logic for API failures
- [ ] Save as `responses.jsonl`
- [ ] Estimated API calls: ~500 convs × ~4 turns × 2 models = ~4,000 calls

### Phase 3: LLM Judge Scoring (~1-2 days)
- [ ] Set up Qwen3-80B-Instruct judge
- [ ] Score all strong model responses (1-10)
- [ ] Score all weak model responses (1-10)
- [ ] Parse and validate JSON scores
- [ ] Save as `scored_results.jsonl`
- [ ] Estimated API calls: ~4,000 turns × 2 responses = ~8,000 calls

### Phase 4: Analysis & Visualization (~1 day)
- [ ] Compute quality gaps for all turns
- [ ] Generate Figure 1a: Quality gap distribution
- [ ] Generate Figure 1b: Intra-conversation variance
- [ ] Generate Figure 1c: Example trajectories
- [ ] Generate Figure 2a: Strategy comparison
- [ ] Generate Figure 2b: Quality by difficulty (key figure)
- [ ] Generate Figure 2c: Cost-quality tradeoff
- [ ] Compute all statistics for Table 1
- [ ] Write motivation section text

---

## 7. Estimated Cost

| Component | # Calls | Est. Cost |
|-----------|---------|-----------|
| Strong model responses (70B) | ~2,000 | $20-40 |
| Weak model responses (8B) | ~2,000 | $2-5 |
| Judge scoring (80B) | ~4,000 | $40-80 |
| **Total** | **~8,000** | **~$60-130** |

> If using local deployment (vLLM), cost is GPU hours only.
> If budget-constrained, reduce sample to 200 conversations (~$25-50).

---

## 8. Paper Writing Template

### §3.1 Turn-Level Difficulty Varies in Multi-Turn Conversations

> Prior work in LLM routing (Ong et al., 2025) has demonstrated that query difficulty varies across independent queries, motivating single-turn routing. We extend this finding to the **multi-turn** setting.
>
> Following established evaluation practices (Zheng et al., 2023; Ong et al., 2025), we define turn-level difficulty as the **quality gap** between a strong model (Llama-3.1-70B) and a weak model (Llama-3.1-8B), scored independently by Qwen3-80B on a 1–10 scale. A larger gap indicates that the weak model is insufficient for the given turn.
>
> We sample 500 multi-turn conversations (≥3 turns) from WildChat (Zhao et al., 2024) and compute the quality gap at each turn. Figure X shows that the gap varies significantly: XX% of turns have a gap ≤ 1 (weak model is adequate), while XX% have a gap ≥ 3 (strong model is necessary). More importantly, Figure Y demonstrates that this variation exists **within individual conversations**: XX% of conversations exhibit a gap standard deviation greater than 1.0, indicating that the optimal routing decision changes across turns.

### §3.2 Single-Model Strategies Are Suboptimal

> We compare three strategies: (1) always using the weak model, (2) always using the strong model, and (3) oracle per-turn routing that selects the best model for each turn.
>
> Figure Z shows that oracle routing achieves XX% of the strong model's quality at only XX% of the cost. The key insight emerges from Figure W: on easy turns (gap ≤ 1), the weak model achieves comparable quality to the strong model (X.X vs X.X), making strong model usage wasteful. However, on hard turns (gap > 3), the weak model's quality drops significantly (X.X vs X.X), necessitating the strong model.
>
> Combined with the difficulty variation shown in §3.1, these results demonstrate that **per-turn routing in multi-turn conversations** can achieve near-strong-model quality at substantially reduced cost.

---

## 9. Potential Reviewer Concerns & Mitigations

| Concern | Mitigation |
|---------|------------|
| "LLM judge is biased" | Cite Zheng et al. 2023: >80% agreement with humans. RouteLLM (ICLR'25), BEST-Route (ICML'25), RouterArena all use LLM-as-judge. |
| "Sample size too small" | 500 convs × ~4 turns = ~2000 data points. Report confidence intervals. Can scale to 1000+ if needed. |
| "Only tested one model pair" | Add ablation with a second pair (e.g., GPT-4o / GPT-4o-mini) in appendix. |
| "Oracle routing is unrealistic" | Oracle is an upper bound. Our actual method (proposed in later sections) approximates it. |
| "Quality gap is circular" | The gap measures difficulty relative to the model pair, which is exactly what routing needs. This is how RouteLLM and Hybrid LLM define difficulty. |
| "Judge from same family as models" | Use different families: Llama for strong/weak, Qwen for judge. Or validate with two judges. |
