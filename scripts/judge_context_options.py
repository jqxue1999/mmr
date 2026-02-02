"""
Different context options for judge evaluation
"""

def option1_current_turn_only(conversation, turn_idx):
    """
    Option 1: Only current turn, no context
    适用于：评估单个回答的质量，不考虑对话连贯性
    """
    user_turns = [msg for msg in conversation if msg["role"] == "user"]
    current_query = user_turns[turn_idx]["content"] if turn_idx < len(user_turns) else ""

    return {
        "context": "",  # No context
        "current_query": current_query
    }


def option2_immediate_context(conversation, turn_idx, window=2):
    """
    Option 2: Include immediate previous turns (sliding window)
    适用于：评估回答时考虑近期上下文，但不需要完整历史
    """
    # Get all messages up to current turn
    messages_so_far = []
    user_turn_count = 0

    for msg in conversation:
        if msg["role"] == "user":
            if user_turn_count > turn_idx:
                break
            user_turn_count += 1
        messages_so_far.append(msg)

    # Take only last 'window' exchanges before current
    start_idx = max(0, len(messages_so_far) - (window * 2 + 1))
    context_messages = messages_so_far[start_idx:-1]  # Exclude current query

    context = "\n".join([
        f"{msg['role'].capitalize()}: {msg['content'][:300]}..."
        for msg in context_messages
    ])

    current_query = messages_so_far[-1]["content"] if messages_so_far else ""

    return {
        "context": context,
        "current_query": current_query
    }


def option3_full_context(conversation, turn_idx):
    """
    Option 3: Include full conversation history up to current turn
    适用于：完整评估对话连贯性和上下文理解
    """
    messages_so_far = []
    user_turn_count = 0

    for msg in conversation:
        if msg["role"] == "user":
            if user_turn_count > turn_idx:
                break
            user_turn_count += 1
        messages_so_far.append(msg)

    # All messages except the current query
    context_messages = messages_so_far[:-1]

    context = "\n".join([
        f"{msg['role'].capitalize()}: {msg['content'][:500]}..."
        for msg in context_messages
    ])

    current_query = messages_so_far[-1]["content"] if messages_so_far else ""

    return {
        "context": context,
        "current_query": current_query
    }


def option4_structured_context(conversation, turn_idx):
    """
    Option 4: Structured context with turn numbers
    适用于：需要judge明确知道对话进展的场景
    """
    messages_so_far = []
    user_turn_count = 0

    for msg in conversation:
        if msg["role"] == "user":
            if user_turn_count > turn_idx:
                break
            user_turn_count += 1
        messages_so_far.append(msg)

    # Build structured context
    context_parts = []
    turn_num = 0

    for i, msg in enumerate(messages_so_far[:-1]):  # Exclude current query
        if msg["role"] == "user":
            turn_num += 1
            context_parts.append(f"[Turn {turn_num} - User]: {msg['content'][:400]}")
        else:
            context_parts.append(f"[Turn {turn_num} - Assistant]: {msg['content'][:400]}")

    context = "\n".join(context_parts)
    current_query = messages_so_far[-1]["content"] if messages_so_far else ""

    return {
        "context": context,
        "current_query": current_query,
        "current_turn_number": turn_idx + 1
    }


# Example usage
def demonstrate_options():
    """Show how different options work"""

    # Example conversation
    conversation = [
        {"role": "user", "content": "What is machine learning?"},
        {"role": "assistant", "content": "Machine learning is a subset of AI..."},
        {"role": "user", "content": "Can you give me an example?"},
        {"role": "assistant", "content": "Sure! Image recognition is a common example..."},
        {"role": "user", "content": "How does image recognition work?"},  # Current turn
    ]

    turn_idx = 2  # Evaluating the third user turn

    print("=== OPTION 1: Current Turn Only ===")
    result = option1_current_turn_only(conversation, turn_idx)
    print(f"Context: {result['context']}")
    print(f"Query: {result['current_query'][:100]}")

    print("\n=== OPTION 2: Immediate Context (window=1) ===")
    result = option2_immediate_context(conversation, turn_idx, window=1)
    print(f"Context:\n{result['context']}")
    print(f"Query: {result['current_query'][:100]}")

    print("\n=== OPTION 3: Full Context ===")
    result = option3_full_context(conversation, turn_idx)
    print(f"Context:\n{result['context'][:300]}...")
    print(f"Query: {result['current_query'][:100]}")

    print("\n=== OPTION 4: Structured Context ===")
    result = option4_structured_context(conversation, turn_idx)
    print(f"Context:\n{result['context'][:300]}...")
    print(f"Turn number: {result['current_turn_number']}")
    print(f"Query: {result['current_query'][:100]}")


# Recommendation for MMR project
RECOMMENDATION = """
For MMR (Multi-turn Routing) Project, I recommend:

1. **For initial experiments**: Option 3 (Full Context)
   - Gives complete picture of conversation flow
   - Helps judge understand if responses build on previous context
   - Important for multi-turn conversation quality

2. **For faster evaluation**: Option 2 (Immediate Context with window=2)
   - Reduces token usage (cheaper/faster)
   - Still provides relevant context
   - Good balance between context and efficiency

3. **For pure response quality**: Option 1 (Current Turn Only)
   - Fastest and cheapest
   - Good if you only care about individual response quality
   - Loses multi-turn coherence evaluation

My suggestion: Start with Option 3 for comprehensive evaluation,
then you can try Option 1 to see if simpler evaluation gives similar routing decisions.
"""

if __name__ == "__main__":
    demonstrate_options()
    print("\n" + "="*50)
    print(RECOMMENDATION)