"""
Phase 3: Judge Scoring for MMR Project

Uses Qwen3-Next-80B-A3B-Instruct as judge to evaluate:
1. Weak model (0.6B) responses
2. Strong model (30B) responses

Outputs scores for routing decisions.
"""

import argparse
import asyncio
import json
from pathlib import Path
import aiohttp
from typing import Dict, List, Tuple

# Judge prompt template for pairwise comparison
JUDGE_PROMPT = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible.

[Conversation Context]
{context}

[User Question]
{question}

[Assistant A's Response]
{response_a}

[Assistant B's Response]
{response_b}

After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[Tie]]" for a tie.
"""

# Alternative: Score-based evaluation
SCORE_BASED_PROMPT = """Please evaluate the quality of the AI assistant's response to the user question. Consider the conversation context and rate the response quality.

[Conversation Context]
{context}

[User Question]
{question}

[Assistant's Response]
{response}

Rate the response on these criteria (1-5 scale):
1. Relevance: How well does it address the question?
2. Accuracy: Is the information correct?
3. Helpfulness: How useful is the response?
4. Clarity: Is it well-written and clear?
5. Completeness: Does it fully answer the question?

Provide your scores in this exact format:
Relevance: [[X]]/5
Accuracy: [[X]]/5
Helpfulness: [[X]]/5
Clarity: [[X]]/5
Completeness: [[X]]/5
Overall: [[X]]/10

Brief explanation:
"""


async def judge_completion(session, api_base, model, messages, temperature=0):
    """Call judge model API."""
    url = f"{api_base}/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    try:
        async with session.post(url, json=payload) as response:
            result = await response.json()
            if response.status == 200:
                return result["choices"][0]["message"]["content"]
            return f"[ERROR] API error: {response.status}"
    except Exception as e:
        return f"[ERROR] Exception: {str(e)}"


def parse_pairwise_verdict(judge_output: str) -> str:
    """Extract verdict from judge output: A, B, or Tie."""
    if "[[A]]" in judge_output:
        return "A"
    elif "[[B]]" in judge_output:
        return "B"
    elif "[[Tie]]" in judge_output:
        return "Tie"
    return "Unknown"


def parse_scores(judge_output: str) -> Dict[str, float]:
    """Extract scores from judge output."""
    scores = {}

    # Extract individual scores
    for metric in ["Relevance", "Accuracy", "Helpfulness", "Clarity", "Completeness"]:
        import re
        pattern = f"{metric}: \\[\\[(\\d)\\]\\]/5"
        match = re.search(pattern, judge_output)
        if match:
            scores[metric.lower()] = int(match.group(1))

    # Extract overall score
    overall_pattern = r"Overall: \[\[(\d+)\]\]/10"
    match = re.search(overall_pattern, judge_output)
    if match:
        scores["overall"] = int(match.group(1))

    return scores


def build_context_string(conversation: List[Dict], turn_idx: int) -> str:
    """Build conversation context up to the current turn."""
    context_messages = []

    for i, msg in enumerate(conversation):
        # Include all messages before the current user turn
        if msg["role"] == "user":
            if len([m for m in conversation[:i+1] if m["role"] == "user"]) > turn_idx:
                break
        context_messages.append(f"{msg['role'].capitalize()}: {msg['content'][:500]}")

    return "\n".join(context_messages)


async def judge_single_turn(
    session,
    api_base,
    model,
    conversation,
    turn_idx,
    weak_response,
    strong_response,
    mode="pairwise"
):
    """Judge a single turn using either pairwise comparison or individual scoring."""

    # Build context
    context = build_context_string(conversation, turn_idx)

    # Find the user query for this turn
    user_turns = [msg for msg in conversation if msg["role"] == "user"]
    if turn_idx >= len(user_turns):
        return None

    user_query = user_turns[turn_idx]["content"]

    if mode == "pairwise":
        # Randomly assign A/B to avoid position bias
        import random
        if random.random() < 0.5:
            response_a, response_b = weak_response, strong_response
            a_is_weak = True
        else:
            response_a, response_b = strong_response, weak_response
            a_is_weak = False

        prompt = JUDGE_PROMPT.format(
            context=context,
            question=user_query,
            response_a=response_a,
            response_b=response_b
        )

        messages = [{"role": "user", "content": prompt}]
        judge_output = await judge_completion(session, api_base, model, messages)

        verdict = parse_pairwise_verdict(judge_output)

        # Convert back to weak/strong/tie
        if verdict == "A":
            winner = "weak" if a_is_weak else "strong"
        elif verdict == "B":
            winner = "strong" if a_is_weak else "weak"
        else:
            winner = "tie"

        return {
            "mode": "pairwise",
            "winner": winner,
            "explanation": judge_output[:500],
            "a_was_weak": a_is_weak
        }

    else:  # score mode
        # Score weak response
        weak_prompt = SCORE_BASED_PROMPT.format(
            context=context,
            question=user_query,
            response=weak_response
        )

        messages = [{"role": "user", "content": weak_prompt}]
        weak_output = await judge_completion(session, api_base, model, messages)
        weak_scores = parse_scores(weak_output)

        # Score strong response
        strong_prompt = SCORE_BASED_PROMPT.format(
            context=context,
            question=user_query,
            response=strong_response
        )

        messages = [{"role": "user", "content": strong_prompt}]
        strong_output = await judge_completion(session, api_base, model, messages)
        strong_scores = parse_scores(strong_output)

        return {
            "mode": "score",
            "weak_scores": weak_scores,
            "strong_scores": strong_scores,
            "weak_explanation": weak_output[:300],
            "strong_explanation": strong_output[:300]
        }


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

    # Prepare judge tasks
    judge_tasks = []

    for conv_hash in conversations:
        if conv_hash not in weak_responses or conv_hash not in strong_responses:
            continue

        weak_turns = weak_responses[conv_hash]["turns"]
        strong_turns = strong_responses[conv_hash]["turns"]

        # Only judge turns where both models succeeded
        for turn_idx in range(min(len(weak_turns), len(strong_turns))):
            weak_resp = weak_turns[turn_idx].get("resp_weak", "")
            strong_resp = strong_turns[turn_idx].get("resp_strong", "")

            if weak_resp.startswith("[ERROR]") or strong_resp.startswith("[ERROR]"):
                continue

            judge_tasks.append({
                "conv_hash": conv_hash,
                "turn_idx": turn_idx,
                "conversation": conversations[conv_hash],
                "weak_response": weak_resp,
                "strong_response": strong_resp,
                "user_query": weak_turns[turn_idx]["user_query"]
            })

    print(f"Will judge {len(judge_tasks)} turns")

    # Run judging
    results = []

    async with aiohttp.ClientSession() as session:
        batch_size = args.batch_size

        for i in range(0, len(judge_tasks), batch_size):
            batch = judge_tasks[i:i+batch_size]

            batch_coroutines = []
            for task in batch:
                coro = judge_single_turn(
                    session,
                    args.api_base,
                    args.model,
                    task["conversation"],
                    task["turn_idx"],
                    task["weak_response"],
                    task["strong_response"],
                    mode=args.mode
                )
                batch_coroutines.append(coro)

            batch_results = await asyncio.gather(*batch_coroutines)

            for task, result in zip(batch, batch_results):
                if result:
                    results.append({
                        "conversation_hash": task["conv_hash"],
                        "turn_idx": task["turn_idx"],
                        "user_query": task["user_query"][:200],
                        "judgment": result
                    })

            print(f"Progress: {min(i+batch_size, len(judge_tasks))}/{len(judge_tasks)}")

            # Save intermediate results
            with open(args.output, "w") as f:
                for r in results:
                    json.dump(r, f, ensure_ascii=False)
                    f.write("\n")

    # Summary statistics
    print("\n=== SUMMARY ===")

    if args.mode == "pairwise":
        weak_wins = sum(1 for r in results if r["judgment"]["winner"] == "weak")
        strong_wins = sum(1 for r in results if r["judgment"]["winner"] == "strong")
        ties = sum(1 for r in results if r["judgment"]["winner"] == "tie")

        total = len(results)
        print(f"Total judged: {total}")
        print(f"Weak wins: {weak_wins} ({weak_wins/total*100:.1f}%)")
        print(f"Strong wins: {strong_wins} ({strong_wins/total*100:.1f}%)")
        print(f"Ties: {ties} ({ties/total*100:.1f}%)")

    else:  # score mode
        weak_avg = {}
        strong_avg = {}

        for r in results:
            for metric, score in r["judgment"]["weak_scores"].items():
                weak_avg[metric] = weak_avg.get(metric, 0) + score
            for metric, score in r["judgment"]["strong_scores"].items():
                strong_avg[metric] = strong_avg.get(metric, 0) + score

        n = len(results)
        print(f"Total judged: {n}")
        print("\nAverage Scores:")
        print("Metric      | Weak (0.6B) | Strong (30B)")
        print("------------|-------------|-------------")
        for metric in weak_avg:
            print(f"{metric:11} | {weak_avg[metric]/n:11.2f} | {strong_avg[metric]/n:12.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Judge model responses")
    parser.add_argument("--api-base", required=True, help="Judge API base URL")
    parser.add_argument("--model", required=True, help="Judge model name")
    parser.add_argument("--conversations", default="data/sampled_conversations.jsonl")
    parser.add_argument("--weak", default="data/weak_responses.jsonl")
    parser.add_argument("--strong", default="data/strong_responses.jsonl")
    parser.add_argument("--output", default="data/judge_scores.jsonl")
    parser.add_argument("--mode", choices=["pairwise", "score"], default="pairwise")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for judging")

    args = parser.parse_args()
    asyncio.run(main(args))