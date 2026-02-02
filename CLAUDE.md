# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Empirical evidence for two claims in the motivation section:
1. In multi-turn conversations, query difficulty varies across turns within the same conversation.
2. Using a single LLM for all turns is suboptimal — routing can achieve near-strong quality at lower cost.

See `task.md` for the full experiment plan.

The baseline experiments establish oracle bounds and evaluate the RouteLLM BERT classifier as a representative single-turn routing baseline. The gap between oracle and BERT baselines represents the improvement space for our adaptive multi-turn routing method.

## Environment Setup

```bash
bash setup.sh
```

Uses `uv` for dependency management. All scripts are run via `uv run python`.

## Key Commands

```bash
# Start vLLM server
uv run python -m vllm.entrypoints.openai.api_server \
    --model <MODEL_NAME> --port <PORT> --tensor-parallel-size <TP>

# Generate responses (weak or strong)
uv run python scripts/02_generate_responses.py \
    --api-base http://localhost:<PORT>/v1 \
    --model <MODEL_NAME> \
    --role <weak|strong> \
    --output data/<role>_responses.jsonl

# Retry failed turns
uv run python scripts/02b_retry_errors.py \
    --api-base http://localhost:<PORT>/v1 \
    --model <MODEL_NAME> \
    --role <weak|strong> \
    --file data/<role>_responses.jsonl

# Fix all errors (starts vLLM with 16K context, retries both models, backups, submits judge)
sbatch scripts/fix_all_errors.slurm

# Run judge evaluation (reads data from blue storage)
sbatch scripts/run_judge.slurm

# Generate motivation figures
uv run python scripts/plot_motivation.py

# Oracle baselines (no GPU needed)
uv run python scripts/05_oracle_baselines.py

# Feature extraction (no GPU needed)
uv run python scripts/06_feature_extraction.py

# RouteLLM baselines: SW + MF + BERT (GPU recommended)
sbatch scripts/run_bert_router.slurm
# Or test on CPU: uv run python scripts/08_routellm_baselines.py --epochs 1 --batch-size 8 --max-length 64 --mf-epochs 2
```

## Architecture

The pipeline is sequential: `01_collect_data.py` → `02_generate_responses.py` → `02b_retry_errors.py` → `03_judge_json.py` → `plot_motivation.py`.

**Data flow**: WildChat-1M (HuggingFace) → filter (English, 2+ turns, query length 10+) → `sampled_conversations.jsonl` (2000 convos) → generate per-turn model responses → `{weak,strong}_responses.jsonl` → judge scoring → `judge_scores_{pairwise,individual}.jsonl` → difficulty analysis & plots.

**Critical design decision**: When generating responses for turn N, the conversation context uses the **original dataset's assistant responses** for turns 0..N-1, not the model's own generated responses. This ensures weak and strong models see identical context, enabling fair comparison.

**Response generation** (`02_generate_responses.py`) processes conversations in batches of 50 with async concurrency (default 64). Failed turns are tagged with `[ERROR]` prefix and can be retried with `02b_retry_errors.py`.

**Judge evaluation** (`03_judge_json.py`) supports two modes:
- **Pairwise**: Compares weak vs strong responses, outputs winner + scores + reasoning as JSON.
- **Individual**: Scores each model separately, outputs score + reasoning as JSON.
- Difficulty indicator = score difference between strong and weak models.
- Random A/B assignment to avoid position bias.
- Context is truncated (1000 chars per prior message) to save tokens.

## Model Configuration

| Role   | Model                              | Status |
|--------|------------------------------------|--------|
| Weak   | Qwen/Qwen3-0.6B                   | ✅ Complete (2000 convos, 9156 turns, 0 errors after fix) |
| Strong | Qwen/Qwen3-30B-A3B-Instruct-2507  | ✅ Complete (2000 convos, 9156 turns, 0 errors after fix) |
| Judge  | Qwen/Qwen3-Next-80B-A3B-Instruct  | ✅ Complete (9130 turns scored, pairwise + individual) |

## Storage Strategy

- **Blue storage** (`/blue/qi855292.ucf/ji757406.ucf/mmr_results/`): Primary data storage. All response files and results live here permanently. Login node only keeps `sampled_conversations.jsonl`.
- **Blue cache** (`/blue/qi855292.ucf/ji757406.ucf/cache/`): All vLLM/torch/triton/flashinfer caches. `~/.cache/vllm` and `~/.cache/flashinfer` are symlinked here. SLURM scripts set `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `VLLM_CACHE_ROOT` to blue.
- **Login node** (`/home/ji757406.ucf/mmr/data/`): Only keeps `sampled_conversations.jsonl` (18MB). All other results on blue.
- **Key files on blue (`mmr_results/`)**:
  - `sampled_conversations.jsonl` — 2000 input conversations
  - `strong_responses_30b_fixed.jsonl` — 30B responses, 0 errors (final)
  - `weak_responses_fixed.jsonl` — 0.6B responses, 0 errors (final)
  - `judge_scores_pairwise.jsonl` — pairwise judge scores (9130 turns)
  - `judge_scores_individual.jsonl` — individual judge scores (9130 turns)
  - `strong_responses_30b_2000_pre_fix.jsonl` — 30B responses before error fix (backup)
  - `strong_responses_80b.jsonl` — old 80B responses (kept for reference, not used)

## Important Conventions

- **Qwen3 thinking mode**: Must be disabled via `chat_template_kwargs: {"enable_thinking": False}` in all API calls, otherwise models waste tokens on `<think>` blocks.
- **Resume support**: All generation scripts skip already-completed conversations on re-run (matched by `conversation_hash`). Safe to restart.
- **Error marking**: Failed API calls store `[ERROR] <message>` as the response text. Check for `startswith("[ERROR]")` to find failures.
- **Response key naming**: The response field is `resp_weak` or `resp_strong` depending on the `--role` argument.
- **Context optimization**: Using 8192 tokens for generation (covers 100% of conversations). Error retry uses 16384 to handle the long-context failures.
- **vLLM memory**: 30B model needs `gpu-memory-utilization=0.90` for 16384 context on single B200. 80B judge needs `0.95` with `max-model-len=8192` on single B200.
- **Cache on blue**: All caches (vllm, flashinfer, torch_inductor, triton) are on blue to persist across SLURM jobs and avoid `/scratch` permission errors.
- **No test suite**. Validation is done by checking error counts in output files.

## Data Format

`sampled_conversations.jsonl` — original conversations with fields: `conversation_hash`, `model`, `turn`, `language`, `conversation` (list of `{role, content}`).

`{weak,strong}_responses.jsonl` — one JSON per line:
```json
{
  "conversation_hash": "abc123...",
  "num_turns": 3,
  "turns": [
    {"turn_idx": 0, "user_query": "...", "resp_weak": "..."}
  ]
}
```

`judge_scores_pairwise.jsonl` — one JSON per turn:
```json
{
  "conversation_hash": "abc123...",
  "turn_idx": 0,
  "mode": "pairwise",
  "judgment": {"winner": "strong", "weak_score": 5, "strong_score": 8, "score_diff": 3, "reasoning": "...", "a_was_weak": true},
  "difficulty_indicator": 3
}
```

`judge_scores_individual.jsonl` — one JSON per turn:
```json
{
  "conversation_hash": "abc123...",
  "turn_idx": 0,
  "mode": "individual",
  "weak_judgment": {"type": "weak", "score": 5, "reasoning": "..."},
  "strong_judgment": {"type": "strong", "score": 8, "reasoning": "..."},
  "score_diff": 3,
  "difficulty_indicator": 3
}
```

## Current Progress

- [x] Phase 1: Data collection — 2000 English convos, 9156 user turns from WildChat
- [x] Phase 2a: Weak model responses — Qwen/Qwen3-0.6B via vLLM
  - 9156/9156 turns, 0 errors (22 connection errors fixed with retry)
  - Output on blue: `weak_responses_fixed.jsonl` (21MB)
- [x] Phase 2b: Strong model responses — Qwen/Qwen3-30B-A3B-Instruct-2507
  - 9156/9156 turns, 0 errors (113 context errors fixed with 16K retry)
  - Output on blue: `strong_responses_30b_fixed.jsonl` (36MB)
- [x] Phase 3: Judge scoring — Qwen/Qwen3-Next-80B-A3B-Instruct
  - 9130/9156 turns scored (26 skipped due to parse failures)
  - Pairwise: strong wins 96.4%, avg score_diff = 4.78
  - Individual: strong avg 9.19, weak avg 4.93, avg diff = 4.27
  - Output on blue: `judge_scores_{pairwise,individual}.jsonl`
- [x] Phase 4: Analysis & visualization
  - 4 motivation figures generated in `plots/`
  - Analysis writeup in `plots/ANALYSIS.md`
  - Key finding: 57.9% of conversations have difficulty range > 2 within turns
  - Key finding: difficulty varies by query content, not turn position
- [x] Phase 5: Oracle baselines
  - 5 strategies: All-Weak, All-Strong, Random, Oracle-Threshold, Oracle-TopK
  - Oracle-TopK: 50% cost → 90.5% quality, 75% cost → 99.0% quality
  - Output: `data/oracle_baselines.json`, `plots/pareto_oracle.png`
- [x] Phase 6: Feature extraction
  - 9,130 turns with 26 features (query, context, dependency)
  - 80/20 train/test split by conversation (7,346/1,784 turns)
  - Output: `data/features.jsonl`, `data/train_test_split.json`
- [x] Phase 8: RouteLLM baselines
  - BERT classifier: bert-base-uncased, freeze 8/12 layers, [CLS] → Linear(768,1)
  - SW router: similarity-weighted ranking with sentence-transformers (all-MiniLM-L6-v2)
  - MF router: matrix factorization with learned prompt/model embeddings
  - BERT: Val AUC=0.732, Test AUC=0.681, F1=0.780, Acc=0.686
  - SW: Test AUC=0.653, MF: Test AUC=0.648
  - Static-BERT and Static-SW: route entire conversation by first query only
  - All router curves close to Random — query-only input insufficient for multi-turn routing
  - Output: `data/routellm_results.json`, `data/bert_router.pt`, `plots/pareto_routellm.png`, `plots/pareto_all.png`
- [x] Phase 9: CATR (Context-Aware Turn Router) — our method v1
  - Same BERT architecture as Phase 8, but input is `[CLS] context [SEP] query [SEP]` instead of `[CLS] query [SEP]`
  - Context: prior user/assistant messages (each truncated to 200 chars), left-truncated to fit 512 tokens
  - CATR-Context: Val AUC=0.699, Test AUC=0.667, F1=0.792, Acc=0.681
  - **Negative result**: CATR worse than BERT baseline (0.667 vs 0.681)
  - Stratified: first-turn AUC=0.737 (good, no context), later-turn AUC=0.644 (worse, context hurts)
  - Early stopped at epoch 4 (patience=3), best val AUC=0.699
  - Hypothesis: raw conversation text as context adds noise; need structured context features or attention-based context selection
  - Output: `data/mmr_results.json`, `data/catr_model.pt`, `plots/pareto_mmr.png`
- [x] Phase 9b: Feature-aware Routers — our method v2
  - **Feature-Only** (sklearn, no GPU): LR, RandomForest, GradientBoosting on 26 handcrafted features
  - **Feature-BERT**: BERT [CLS] (768d) concat 26 features → MLP(128) → sigmoid
  - Query tokenization identical to RouteLLM BERT baseline (max_length=128) — context enters as compressed numeric features
  - Feat-BERT: Val AUC=0.705, **Test AUC=0.688**, F1=0.793, Acc=0.701 — **beats BERT baseline (+0.007)**
  - Stratified: first-turn AUC=0.762, later-turn AUC=0.664 (both improved over CATR v1)
  - Feature-only routers weaker than BERT (best: Feat-RF AUC=0.638) — text encoding still essential
  - Key insight: structured features complement query text better than raw conversation context
  - Output: `data/mmr_results.json`, `data/feat_bert_model.pt`, `plots/pareto_mmr.png`

## Key Results

| Metric | Pairwise | Individual |
|--------|----------|------------|
| Turns evaluated | 9,130 | 9,130 |
| Strong avg score | — | 9.19 ± 1.68 |
| Weak avg score | — | 4.93 ± 2.71 |
| Avg score diff (strong−weak) | 4.78 ± 2.39 | 4.27 ± 2.86 |
| Strong win rate | 96.4% | — |
| Conversations with difficulty range > 2 | 57.9% | 65.9% |
| Conversations with difficulty range > 5 | 15.9% | 39.3% |

## Oracle Baseline Results

| Strategy | AUC | Cost@90% quality | Cost@95% quality | Cost@99% quality |
|----------|-----|-------------------|-------------------|-------------------|
| Random | 7.060 | 90.0% | 95.0% | 99.0% |
| Oracle-Threshold | 8.933 | 2.5% | 12.1% | 74.1% |
| Oracle-TopK | 8.606 | 50.0% | 60.0% | 87.5% |

- All-Weak quality: 4.927
- All-Strong quality: 9.193
- Quality targets: 90% = 8.273, 95% = 8.733, 99% = 9.101

**Key insight**: Oracle-Threshold achieves 95% of strong quality at only 12.1% cost — huge savings potential. The gap between Oracle and learned routers (BERT) represents our method's improvement space.

## RouteLLM Baseline Results

| Router | Val AUC | Test AUC | F1 | Accuracy |
|--------|---------|----------|----|----------|
| BERT (per-turn) | 0.732 | 0.681 | 0.780 | 0.686 |
| SW (per-turn) | — | 0.653 | 0.788 | 0.650 |
| MF (per-turn) | 0.699 | 0.648 | 0.776 | 0.665 |
| Static-BERT (route once) | — | — | — | — |
| Static-SW (route once) | — | — | — | — |

- All routers trained/evaluated on B200 GPU
- BERT: 5 epochs (early stopped at epoch 3), batch_size=32, lr=2e-5, freeze bottom 8/12 layers
- SW: similarity-weighted ranking with all-MiniLM-L6-v2 embeddings, gamma=0.5 (no training)
- MF: matrix factorization with learned prompt/model embeddings, hidden_dim=128, 20 epochs (early stopped at epoch 6)
- All Pareto curves close to Random baseline — query-only input insufficient for multi-turn routing
- Large gap between Oracle-TopK and all routers → multi-turn context is needed for better routing
- BERT > MF ≈ SW > Random in terms of test AUC
- Static variants (route once) perform similarly to per-turn variants → routing frequency alone doesn't help without context

## MMR Results (Our Method)

### v1: CATR-Context (raw text context — negative result)

| Router | Val AUC | Test AUC | F1 | Accuracy |
|--------|---------|----------|----|----------|
| CATR-Context (per-turn) | 0.699 | 0.667 | 0.792 | 0.681 |

- **Negative result**: adding raw conversation context hurts performance (ΔAUC = -0.014 vs BERT)
- Raw text context adds noise: 512 tokens mostly filled with irrelevant history, diluting query signal
- Training: 10 epochs max, early stopped at epoch 4, patience=3

### v2: Feature-aware Routers (structured context — positive result)

| Router | Val AUC | Test AUC | F1 | Accuracy | Δ vs BERT |
|--------|---------|----------|----|----------|-----------|
| Feat-LR | 0.652 | 0.621 | 0.779 | 0.650 | -0.060 |
| Feat-RF | 0.684 | 0.638 | 0.788 | 0.665 | -0.043 |
| Feat-GB | 0.677 | 0.625 | 0.781 | 0.674 | -0.056 |
| **Feat-BERT** | **0.705** | **0.688** | **0.793** | **0.701** | **+0.007** |

| Router | First-turn AUC | Later-turn AUC |
|--------|---------------|----------------|
| CATR-Context (v1) | 0.737 | 0.644 |
| Feat-LR | 0.658 | 0.608 |
| Feat-RF | 0.677 | 0.617 |
| Feat-GB | 0.699 | 0.599 |
| **Feat-BERT** | **0.762** | **0.664** |

- **Feat-BERT beats BERT baseline**: BERT query encoder (max_length=128) + 26 structured features → MLP
- Feature-only routers are weaker than BERT → text encoding is essential, features alone insufficient
- Feat-BERT improves both first-turn (+0.025 vs CATR) and later-turn (+0.020 vs CATR) AUC
- Top features (GB importance): avg_prior_response_len, query_len_chars, avg_prior_query_len, avg_word_length
- Architecture: BERT [CLS] (768d) ‖ features (26d) → Dropout(0.1) → Linear(794, 128) → ReLU → Dropout(0.1) → Linear(128, 1)
- Early stopped at epoch 5 (patience=3), best val AUC=0.705

## Baseline Design Space

| Baseline | Source | Design Space Position |
|----------|--------|----------------------|
| All-Weak / All-Strong | Oracle | Cost/quality bounds |
| Random | Oracle | Random routing |
| Oracle-TopK | Oracle | Upper bound (per-turn, ranked) |
| Oracle-Threshold | Oracle | Upper bound (per-turn, threshold) |
| BERT (RouteLLM) | RouteLLM ICLR'25 | Route Always + Query Only |
| SW (RouteLLM) | RouteLLM ICLR'25 | Route Always + Query Only |
| MF (RouteLLM) | RouteLLM ICLR'25 | Route Always + Query Only |
| Static-BERT | RouteLLM ICLR'25 | Route Once + Query Only |
| Static-SW | RouteLLM ICLR'25 | Route Once + Query Only |
| CATR-Context | Ours (v1) | Route Always + Raw Context + Query |
| Feat-LR / Feat-RF / Feat-GB | Ours (v2) | Route Always + Structured Features Only |
| Feat-BERT | Ours (v2) | Route Always + Structured Features + Query |

**Turn independence assumption**: Oracle baselines treat each turn independently (routing decisions don't affect subsequent turns' quality). This is optimistic but acceptable for baselines since the data uses original context for both models.

## Known Issues & Fixes

- **Pairwise score mapping bug (fixed)**: `03_judge_json.py` had a bug where `score_a`/`score_b` were incorrectly mapped to `weak_score`/`strong_score` when the judge chose winner=B. Fixed in code and in saved `judge_scores_pairwise.jsonl`.
- **vLLM scratch permission errors**: Torch inductor cache defaulted to `/scratch/local/<old_job_id>` which became inaccessible after job ended. Fixed by setting all caches to blue storage.

## Script Reference

| Script | Purpose |
|--------|---------|
| `01_collect_data.py` | Download & filter WildChat-1M → 2000 convos |
| `02_generate_responses.py` | Generate per-turn responses (weak or strong) |
| `02b_retry_errors.py` | Retry failed turns in a response file |
| `03_judge_json.py` | Judge evaluation with JSON output (pairwise/individual) |
| `04_analyze_difficulty.py` | Analyze difficulty variation, generate plots |
| `plot_motivation.py` | Generate 4 motivation figures (in `plots/`) |
| `05_oracle_baselines.py` | Oracle routing strategies (All-Weak/Strong, Random, TopK, Threshold) |
| `06_feature_extraction.py` | Extract per-turn features + train/test split |
| `08_routellm_baselines.py` | BERT + SW + MF routers + Static variants |
| `09_mmr_router.py` | MMR routers: Feature-Only (LR/RF/GB) + Feature-BERT |
| `fix_all_errors.slurm` | Fix all errors → backup → auto-submit judge |
| `run_judge.slurm` | Run judge evaluation (reads from blue) |
| `run_strong_30b.slurm` | Generate 30B strong responses (completed) |
| `run_bert_router.slurm` | Train BERT router on GPU (1x B200, ~1 hour) |
| `run_mmr.slurm` | Train CATR router on GPU (1x B200) |
