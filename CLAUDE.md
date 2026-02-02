# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Empirical evidence for two claims in the motivation section:
1. In multi-turn conversations, query difficulty varies across turns within the same conversation.
2. Using a single LLM for all turns is suboptimal — routing can achieve near-strong quality at lower cost.

See `task.md` for the full experiment plan, including judge scoring (Phase 3) and analysis/visualization (Phase 4).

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
| `fix_all_errors.slurm` | Fix all errors → backup → auto-submit judge |
| `run_judge.slurm` | Run judge evaluation (reads from blue) |
| `run_strong_30b.slurm` | Generate 30B strong responses (completed) |
