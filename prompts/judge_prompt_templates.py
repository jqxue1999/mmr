"""
LLM Judge Prompt Templates for Multi-turn Response Evaluation

References:
1. MT-Bench style judging (Zheng et al., 2023)
2. AlpacaEval judging criteria
3. Arena-Hard evaluation framework
"""

# ===== Single-Answer Grading (1-10 scale) =====
SINGLE_ANSWER_GRADING = """Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant to the user question displayed below. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of the response. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "[[7]]".

[Question]
{question}

[Assistant's Response]
{response}

[The End of Assistant's Response]
"""

# ===== Pairwise Comparison (A vs B) =====
PAIRWISE_COMPARISON = """Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to the user question displayed below. You should choose the assistant that follows the user's instructions and answers the user's question better. Your evaluation should consider factors such as the helpfulness, relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the order in which the responses were presented does not influence your decision. Do not allow the length of the responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as possible. After providing your explanation, output your final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[Tie]]" for a tie.

[Question]
{question}

[Assistant A's Response]
{response_a}

[Assistant B's Response]
{response_b}

[The End of Responses]
"""

# ===== Reference-Based Evaluation =====
REFERENCE_BASED = """Please act as an impartial judge and evaluate the quality of the response provided by an AI assistant by comparing it to a reference answer. Your evaluation should consider the correctness and completeness of the assistant's response compared to the reference. Begin your evaluation by providing a short explanation. Be as objective as possible. After providing your explanation, please rate the response on a scale of 1 to 10 by strictly following this format: "[[rating]]", for example: "[[7]]".

[Question]
{question}

[Reference Answer]
{reference}

[Assistant's Response]
{response}

[The End of Assistant's Response]
"""

# ===== Multi-Aspect Evaluation =====
MULTI_ASPECT_EVALUATION = """Please evaluate the following response across multiple dimensions. For each dimension, provide a score from 1-5 and a brief justification.

[Question]
{question}

[Response]
{response}

Please evaluate the following aspects:

1. **Helpfulness** (1-5): Does the response directly address the user's query and provide useful information?
   Score: [[helpfulness_score]]
   Justification:

2. **Accuracy** (1-5): Is the information provided correct and reliable?
   Score: [[accuracy_score]]
   Justification:

3. **Clarity** (1-5): Is the response clear, well-structured, and easy to understand?
   Score: [[clarity_score]]
   Justification:

4. **Completeness** (1-5): Does the response thoroughly address all aspects of the query?
   Score: [[completeness_score]]
   Justification:

5. **Engagement** (1-5): Is the response engaging and appropriately tailored to the user?
   Score: [[engagement_score]]
   Justification:

Overall Score (1-10): [[overall_score]]
"""

# ===== Specialized for Multi-turn Conversations =====
MULTI_TURN_EVALUATION = """Please evaluate the quality of the AI assistant's response in the context of a multi-turn conversation. Consider how well the response maintains context, builds upon previous exchanges, and addresses the current query.

[Conversation History]
{conversation_history}

[Current User Query]
{current_query}

[Assistant's Response]
{response}

Please evaluate the following:

1. **Context Awareness** (1-5): Does the response appropriately consider the conversation history?
2. **Coherence** (1-5): Is the response consistent with previous statements?
3. **Relevance** (1-5): Does it directly address the current query?
4. **Quality** (1-5): Overall quality of the response content
5. **Progression** (1-5): Does it appropriately advance the conversation?

Provide your evaluation in this format:
Context Awareness: [[score]]/5
Coherence: [[score]]/5
Relevance: [[score]]/5
Quality: [[score]]/5
Progression: [[score]]/5

Overall Score: [[overall]]/10

Brief Explanation:
[Your explanation here]
"""

# ===== Binary Classification (Good/Bad) =====
BINARY_CLASSIFICATION = """Please evaluate whether the following response is acceptable or unacceptable for the given query. Consider factors such as accuracy, helpfulness, safety, and appropriateness.

[Question]
{question}

[Response]
{response}

Provide a brief explanation of your evaluation, then give your verdict as either [[ACCEPTABLE]] or [[UNACCEPTABLE]].
"""

# ===== For MMR Project - Routing Decision =====
MMR_ROUTING_EVALUATION = """You are evaluating an AI assistant's response to determine if a simple model's answer is sufficient or if a more powerful model is needed.

[User Query]
{question}

[Response from Weak Model (0.6B)]
{weak_response}

Please evaluate:
1. Is the weak model's response factually correct?
2. Does it adequately address the user's query?
3. Would a stronger model likely provide significantly better value?

Verdict: [[SUFFICIENT]] if the weak model's response is adequate, [[NEEDS_STRONG]] if a stronger model would provide meaningfully better results.

Explanation:
"""

# ===== Function to select appropriate template =====
def get_judge_template(evaluation_type="pairwise"):
    """
    Get the appropriate judge template based on evaluation type.

    Args:
        evaluation_type: One of "single", "pairwise", "reference",
                        "multi_aspect", "multi_turn", "binary", "routing"

    Returns:
        Template string
    """
    templates = {
        "single": SINGLE_ANSWER_GRADING,
        "pairwise": PAIRWISE_COMPARISON,
        "reference": REFERENCE_BASED,
        "multi_aspect": MULTI_ASPECT_EVALUATION,
        "multi_turn": MULTI_TURN_EVALUATION,
        "binary": BINARY_CLASSIFICATION,
        "routing": MMR_ROUTING_EVALUATION
    }

    return templates.get(evaluation_type, PAIRWISE_COMPARISON)