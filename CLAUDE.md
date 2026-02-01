# MMR - Multi-turn LLM Routing Motivation Experiment

## Project Overview

Empirical evidence for two claims in the motivation section:
1. In multi-turn conversations, query difficulty varies across turns within the same conversation.
2. Using a single LLM for all turns is suboptimal — routing can achieve near-strong quality at lower cost.

## Project Structure

```
mmr/
├── CLAUDE.md                         # This file
├── pyproject.toml                    # uv project config
├── setup.sh                          # Run this to init environment on new server
├── task.md                           # Full experiment plan
├── data/
│   ├── sampled_conversations.jsonl   # 500 filtered English multi-turn convos from WildChat
│   └── weak_responses.jsonl          # Qwen3-0.6B responses (DONE, 2700 turns)
│   └── strong_responses.jsonl        # Qwen3-Next-80B-A3B responses (TODO)
├── scripts/
│   ├── 01_collect_data.py            # Download & filter WildChat → sampled_conversations.jsonl
│   ├── 02_generate_responses.py      # Generate model responses (weak or strong) via vLLM
│   ├── 02b_retry_errors.py           # Retry failed turns in a responses file
│   └── run_strong.slurm             # Slurm job script for strong model
└── logs/                             # Slurm logs
```

## Environment Setup

```bash
bash setup.sh
```

This installs uv (if missing), creates venv, installs all dependencies (vllm, datasets, aiohttp, etc.), and verifies GPU availability.

## Current Progress

- [x] Phase 1: Data collection — 500 convos, 2700 user turns from WildChat
- [x] Phase 2a: Weak model responses — Qwen/Qwen3-0.6B via vLLM (complete, 0 errors)
- [ ] Phase 2b: Strong model responses — Qwen/Qwen3-Next-80B-A3B-Instruct
- [ ] Phase 3: Judge scoring (Qwen3-80B-Instruct) — deferred, needs larger GPU
- [ ] Phase 4: Analysis & visualization

## Key Commands

### Generate responses (requires vLLM server running)

```bash
# Start vLLM server
uv run python -m vllm.entrypoints.openai.api_server \
    --model <MODEL_NAME> --port <PORT> --tensor-parallel-size <TP>

# Generate responses
uv run python scripts/02_generate_responses.py \
    --api-base http://localhost:<PORT>/v1 \
    --model <MODEL_NAME> \
    --role <weak|strong> \
    --output data/<role>_responses.jsonl

# Retry errors
uv run python scripts/02b_retry_errors.py \
    --api-base http://localhost:<PORT>/v1 \
    --model <MODEL_NAME> \
    --role <weak|strong> \
    --file data/<role>_responses.jsonl
```

### Run strong model via Slurm

```bash
mkdir -p logs
sbatch scripts/run_strong.slurm
```

## Model Configuration

| Role   | Model                              | Status |
|--------|------------------------------------|--------|
| Weak   | Qwen/Qwen3-0.6B                   | Done   |
| Strong | Qwen/Qwen3-Next-80B-A3B-Instruct  | TODO   |
| Judge  | Qwen3-80B-Instruct                 | Later  |

## Data Format

`weak_responses.jsonl` / `strong_responses.jsonl` — one JSON per line:

```json
{
  "conversation_hash": "abc123...",
  "num_turns": 3,
  "turns": [
    {
      "turn_idx": 0,
      "user_query": "...",
      "resp_weak": "..."
    }
  ]
}
```

Context for each turn uses the **original dataset's assistant responses** (not the generated ones), ensuring fair comparison between weak and strong models.

## Notes

- Qwen3 models have thinking mode (`<think>` tags) — disabled via `chat_template_kwargs: {"enable_thinking": false}` in API calls.
- Scripts support **resume**: re-running skips already-completed conversations.
- `run_strong.slurm` defaults: TP=2, port 8010, max-concurrent=8. Edit the config section at top of the file to adjust.
