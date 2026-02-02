"""
Phase 3: Judge Scoring with JSON Output
Supports both pairwise comparison and individual scoring
"""

import argparse
import asyncio
import json
from pathlib import Path
import aiohttp
from typing import Dict, List, Optional
import re

# ===== Individual Scoring Prompt =====
INDIVIDUAL_SCORE_PROMPT = """Please evaluate the quality of this AI assistant's response. Consider the conversation context and rate the response quality.

[Conversation Context]
{context}

[User Question]
{question}

[Assistant's Response]
{response}

Evaluate the response and provide your assessment in JSON format. Be objective and consider:
- Relevance: How well it addresses the question
- Accuracy: Correctness of information
- Helpfulness: How useful the response is
- Clarity: How clear and well-structured
- Completeness: How thoroughly it answers

Output ONLY a valid JSON object with this exact structure:
{{
  "score": <integer from 1 to 10>,
  "reasoning": "<brief explanation of your score in 2-3 sentences>"
}}
"""

# ===== Pairwise Comparison Prompt =====
PAIRWISE_PROMPT = """Please compare the quality of responses from two AI assistants to the same question.

[Conversation Context]
{context}

[User Question]
{question}

[Assistant A's Response]
{response_a}

[Assistant B's Response]
{response_b}

Compare the two responses objectively. Consider relevance, accuracy, helpfulness, clarity, and completeness. Do not let response length influence your judgment.

Output ONLY a valid JSON object with this exact structure:
{{
  "winner": "<'A' or 'B' or 'tie'>",
  "score_a": <integer from 1 to 10>,
  "score_b": <integer from 1 to 10>,
  "reasoning": "<brief explanation in 2-3 sentences>"
}}
"""


async def judge_completion(session, api_base, model, messages, temperature=0):
    """Call judge model API."""
    url = f"{api_base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 512,  # JSON output is shorter
        "chat_template_kwargs": {"enable_thinking": False}
    }

    try:
        async with session.post(url, json=payload) as response:
            result = await response.json()
            if response.status == 200:
                return result["choices"][0]["message"]["content"]
            return None
    except Exception as e:
        print(f"API error: {e}")
        return None


def parse_json_response(response_text: str) -> Optional[Dict]:
    """Extract JSON from judge response."""
    if not response_text:
        return None

    # Try to find JSON in the response
    try:
        # First try direct parse
        return json.loads(response_text)
    except:
        # Try to extract JSON from text
        json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass

    return None


def build_context(conversation: List[Dict], turn_idx: int, max_chars: int = 1000) -> str:
    """Build conversation context up to current turn."""
    context_messages = []
    user_count = 0

    for msg in conversation:
        if msg["role"] == "user":
            if user_count >= turn_idx:
                break
            user_count += 1

        # Include this message in context
        truncated = msg["content"][:max_chars] if len(msg["content"]) > max_chars else msg["content"]
        if len(msg["content"]) > max_chars:
            truncated += "..."
        context_messages.append(f"{msg['role'].capitalize()}: {truncated}")

    return "\n".join(context_messages) if context_messages else "[No prior context]"


async def evaluate_individual(
    session,
    api_base,
    model,
    conversation,
    turn_idx,
    response,
    response_type
):
    """Score a single response."""

    # Build context
    context = build_context(conversation, turn_idx)

    # Get current question
    user_turns = [msg for msg in conversation if msg["role"] == "user"]
    if turn_idx >= len(user_turns):
        return None

    question = user_turns[turn_idx]["content"]

    # Create prompt
    prompt = INDIVIDUAL_SCORE_PROMPT.format(
        context=context,
        question=question,
        response=response
    )

    messages = [{"role": "user", "content": prompt}]

    # Get judge response
    judge_output = await judge_completion(session, api_base, model, messages)

    # Parse JSON
    result = parse_json_response(judge_output)

    if result and "score" in result:
        return {
            "type": response_type,
            "score": result.get("score", 0),
            "reasoning": result.get("reasoning", "No reasoning provided")
        }

    return None


async def evaluate_pairwise(
    session,
    api_base,
    model,
    conversation,
    turn_idx,
    weak_response,
    strong_response
):
    """Compare two responses."""

    # Build context
    context = build_context(conversation, turn_idx)

    # Get current question
    user_turns = [msg for msg in conversation if msg["role"] == "user"]
    if turn_idx >= len(user_turns):
        return None

    question = user_turns[turn_idx]["content"]

    # Randomly assign A/B to avoid position bias
    import random
    if random.random() < 0.5:
        response_a, response_b = weak_response, strong_response
        a_is_weak = True
    else:
        response_a, response_b = strong_response, weak_response
        a_is_weak = False

    # Create prompt
    prompt = PAIRWISE_PROMPT.format(
        context=context,
        question=question,
        response_a=response_a,
        response_b=response_b
    )

    messages = [{"role": "user", "content": prompt}]

    # Get judge response
    judge_output = await judge_completion(session, api_base, model, messages)

    # Parse JSON
    result = parse_json_response(judge_output)

    if result and "winner" in result:
        # Map back to weak/strong
        if result["winner"] == "A":
            actual_winner = "weak" if a_is_weak else "strong"
            weak_score = result["score_a"] if a_is_weak else result["score_b"]
            strong_score = result["score_b"] if a_is_weak else result["score_a"]
        elif result["winner"] == "B":
            actual_winner = "strong" if a_is_weak else "weak"
            weak_score = result["score_a"] if a_is_weak else result["score_b"]
            strong_score = result["score_b"] if a_is_weak else result["score_a"]
        else:  # tie
            actual_winner = "tie"
            weak_score = result["score_a"] if a_is_weak else result["score_b"]
            strong_score = result["score_b"] if a_is_weak else result["score_a"]

        return {
            "winner": actual_winner,
            "weak_score": weak_score,
            "strong_score": strong_score,
            "score_diff": strong_score - weak_score,
            "reasoning": result.get("reasoning", "No reasoning provided"),
            "a_was_weak": a_is_weak
        }

    return None


async def main(args):
    # Load data
    print("Loading data...")

    # Load original conversations
    conversations = {}
    with open(args.conversations) as f:
        for line in f:
            conv = json.loads(line)
            conversations[conv["conversation_hash"]] = conv["conversation"]

    # Load weak responses
    weak_responses = {}
    with open(args.weak) as f:
        for line in f:
            result = json.loads(line)
            weak_responses[result["conversation_hash"]] = result

    # Load strong responses
    strong_responses = {}
    with open(args.strong) as f:
        for line in f:
            result = json.loads(line)
            strong_responses[result["conversation_hash"]] = result

    print(f"Loaded {len(conversations)} conversations")

    # Prepare tasks
    tasks = []

    for conv_hash in conversations:
        if conv_hash not in weak_responses or conv_hash not in strong_responses:
            continue

        weak_turns = weak_responses[conv_hash]["turns"]
        strong_turns = strong_responses[conv_hash]["turns"]

        for turn_idx in range(min(len(weak_turns), len(strong_turns))):
            weak_resp = weak_turns[turn_idx].get("resp_weak", "")
            strong_resp = strong_turns[turn_idx].get("resp_strong", "")

            # Skip if either has error
            if weak_resp.startswith("[ERROR]") or strong_resp.startswith("[ERROR]"):
                continue

            tasks.append({
                "conv_hash": conv_hash,
                "turn_idx": turn_idx,
                "conversation": conversations[conv_hash],
                "weak_response": weak_resp,
                "strong_response": strong_resp,
                "user_query": weak_turns[turn_idx]["user_query"]
            })

    print(f"Will evaluate {len(tasks)} turns")

    # Run evaluation
    results = []

    async with aiohttp.ClientSession() as session:
        batch_size = args.batch_size

        for i in range(0, len(tasks), batch_size):
            batch = tasks[i:i+batch_size]

            if args.mode == "pairwise":
                # Pairwise comparison
                batch_coros = []
                for task in batch:
                    coro = evaluate_pairwise(
                        session, args.api_base, args.model,
                        task["conversation"], task["turn_idx"],
                        task["weak_response"], task["strong_response"]
                    )
                    batch_coros.append(coro)

                batch_results = await asyncio.gather(*batch_coros)

                for task, result in zip(batch, batch_results):
                    if result:
                        results.append({
                            "conversation_hash": task["conv_hash"],
                            "turn_idx": task["turn_idx"],
                            "mode": "pairwise",
                            "judgment": result,
                            "difficulty_indicator": result["score_diff"]  # Key metric!
                        })

            else:  # individual mode
                # Score weak and strong separately
                weak_coros = []
                strong_coros = []

                for task in batch:
                    weak_coro = evaluate_individual(
                        session, args.api_base, args.model,
                        task["conversation"], task["turn_idx"],
                        task["weak_response"], "weak"
                    )
                    strong_coro = evaluate_individual(
                        session, args.api_base, args.model,
                        task["conversation"], task["turn_idx"],
                        task["strong_response"], "strong"
                    )
                    weak_coros.append(weak_coro)
                    strong_coros.append(strong_coro)

                weak_results = await asyncio.gather(*weak_coros)
                strong_results = await asyncio.gather(*strong_coros)

                for task, weak_result, strong_result in zip(batch, weak_results, strong_results):
                    if weak_result and strong_result:
                        score_diff = strong_result["score"] - weak_result["score"]
                        results.append({
                            "conversation_hash": task["conv_hash"],
                            "turn_idx": task["turn_idx"],
                            "mode": "individual",
                            "weak_judgment": weak_result,
                            "strong_judgment": strong_result,
                            "score_diff": score_diff,
                            "difficulty_indicator": score_diff  # Key metric!
                        })

            print(f"Progress: {min(i+batch_size, len(tasks))}/{len(tasks)}")

            # Save intermediate results
            with open(args.output, "w") as f:
                for r in results:
                    json.dump(r, f, ensure_ascii=False)
                    f.write("\n")

    # Analysis
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)

    if args.mode == "pairwise":
        weak_wins = sum(1 for r in results if r["judgment"]["winner"] == "weak")
        strong_wins = sum(1 for r in results if r["judgment"]["winner"] == "strong")
        ties = sum(1 for r in results if r["judgment"]["winner"] == "tie")

        avg_diff = sum(r["difficulty_indicator"] for r in results) / len(results)

        print(f"Total evaluated: {len(results)}")
        print(f"Weak wins: {weak_wins} ({weak_wins/len(results)*100:.1f}%)")
        print(f"Strong wins: {strong_wins} ({strong_wins/len(results)*100:.1f}%)")
        print(f"Ties: {ties} ({ties/len(results)*100:.1f}%)")
        print(f"\nAverage score difference (strong - weak): {avg_diff:.2f}")

    else:  # individual mode
        weak_scores = [r["weak_judgment"]["score"] for r in results]
        strong_scores = [r["strong_judgment"]["score"] for r in results]
        score_diffs = [r["score_diff"] for r in results]

        print(f"Total evaluated: {len(results)}")
        print(f"\nWeak model:")
        print(f"  Average score: {sum(weak_scores)/len(weak_scores):.2f}")
        print(f"  Min/Max: {min(weak_scores)}/{max(weak_scores)}")

        print(f"\nStrong model:")
        print(f"  Average score: {sum(strong_scores)/len(strong_scores):.2f}")
        print(f"  Min/Max: {min(strong_scores)}/{max(strong_scores)}")

        print(f"\nScore differences (strong - weak):")
        print(f"  Average: {sum(score_diffs)/len(score_diffs):.2f}")
        print(f"  Min/Max: {min(score_diffs)}/{max(score_diffs)}")

    # Difficulty analysis
    print("\n" + "="*70)
    print("DIFFICULTY VARIATION ANALYSIS")
    print("="*70)

    # Group by conversation
    conv_difficulties = {}
    for r in results:
        conv_hash = r["conversation_hash"]
        if conv_hash not in conv_difficulties:
            conv_difficulties[conv_hash] = []
        conv_difficulties[conv_hash].append((r["turn_idx"], r["difficulty_indicator"]))

    # Calculate variance within conversations
    variances = []
    for conv_hash, turns in conv_difficulties.items():
        if len(turns) > 1:
            turns.sort(key=lambda x: x[0])  # Sort by turn index
            scores = [t[1] for t in turns]
            avg = sum(scores) / len(scores)
            variance = sum((s - avg) ** 2 for s in scores) / len(scores)
            variances.append(variance)

    avg_variance = sum(variances) / len(variances) if variances else 0

    print(f"Conversations with multiple turns: {len(variances)}")
    print(f"Average within-conversation difficulty variance: {avg_variance:.3f}")
    print(f"This indicates {'HIGH' if avg_variance > 1.0 else 'MODERATE' if avg_variance > 0.5 else 'LOW'} difficulty variation across turns")

    # Find examples of high variation
    high_var_examples = []
    for conv_hash, turns in conv_difficulties.items():
        if len(turns) > 2:
            scores = [t[1] for t in turns]
            if max(scores) - min(scores) > 3:  # High variation
                high_var_examples.append({
                    "conv": conv_hash[:10],
                    "turns": len(turns),
                    "range": f"{min(scores):.1f} to {max(scores):.1f}"
                })

    if high_var_examples:
        print(f"\nExamples of high difficulty variation (>3 points):")
        for ex in high_var_examples[:5]:
            print(f"  Conv {ex['conv']}...: {ex['turns']} turns, difficulty {ex['range']}")

    print("\n✅ Judge evaluation complete!")
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Judge model responses with JSON output")
    parser.add_argument("--api-base", required=True, help="Judge API base URL")
    parser.add_argument("--model", required=True, help="Judge model name")
    parser.add_argument("--conversations", default="data/sampled_conversations.jsonl")
    parser.add_argument("--weak", default="data/weak_responses.jsonl")
    parser.add_argument("--strong", default="data/strong_responses.jsonl")
    parser.add_argument("--output", default="data/judge_scores.jsonl")
    parser.add_argument("--mode", choices=["pairwise", "individual"], default="pairwise",
                       help="Pairwise comparison or individual scoring")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for judging")

    args = parser.parse_args()
    asyncio.run(main(args))