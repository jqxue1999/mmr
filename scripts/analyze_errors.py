"""
Analyze errors in generated responses to understand patterns.
"""

import json
from pathlib import Path
import re

def analyze_errors(file_path, role="strong"):
    """Analyze error patterns in responses."""
    resp_key = f"resp_{role}"

    # Error categories
    error_types = {
        "context_length": [],
        "connection": [],
        "timeout": [],
        "other": []
    }

    total_turns = 0
    total_errors = 0

    with open(file_path) as f:
        for line_num, line in enumerate(f):
            result = json.loads(line)
            conv_hash = result["conversation_hash"]

            for turn in result["turns"]:
                total_turns += 1
                resp = turn.get(resp_key, "")

                if resp.startswith("[ERROR]"):
                    total_errors += 1
                    error_info = {
                        "conv_hash": conv_hash,
                        "turn_idx": turn["turn_idx"],
                        "line_num": line_num,
                        "error": resp[:200]  # First 200 chars
                    }

                    # Categorize error
                    if "context length" in resp or "max_tokens" in resp:
                        error_types["context_length"].append(error_info)
                    elif "connection" in resp.lower() or "timeout" in resp.lower():
                        error_types["connection"].append(error_info)
                    elif "timed out" in resp.lower():
                        error_types["timeout"].append(error_info)
                    else:
                        error_types["other"].append(error_info)

    # Print analysis
    print("=" * 70)
    print("ERROR ANALYSIS REPORT")
    print("=" * 70)
    print(f"File: {file_path}")
    print(f"Total turns: {total_turns}")
    print(f"Total errors: {total_errors} ({total_errors/total_turns*100:.1f}%)")
    print()

    print("Error Breakdown:")
    for error_type, errors in error_types.items():
        if errors:
            print(f"\n{error_type.upper()} ({len(errors)} errors):")
            print("-" * 40)

            # Show first 3 examples
            for i, err in enumerate(errors[:3]):
                print(f"  Conv {err['conv_hash'][:10]}..., Turn {err['turn_idx']}")
                print(f"    {err['error'][:100]}...")

            if len(errors) > 3:
                print(f"  ... and {len(errors) - 3} more")

    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS:")
    print("=" * 70)

    if error_types["context_length"]:
        print(f"• {len(error_types['context_length'])} context length errors:")
        print("  - Use 02c_handle_long_context.py to retry with adaptive max_tokens")
        print("  - Or use a server with larger context window (16K or 32K)")

    if error_types["connection"] or error_types["timeout"]:
        total_network = len(error_types["connection"]) + len(error_types["timeout"])
        print(f"• {total_network} network/timeout errors:")
        print("  - Use 02b_retry_errors.py to retry these")
        print("  - Consider reducing --max-concurrent if frequent")

    if error_types["other"]:
        print(f"• {len(error_types['other'])} other errors:")
        print("  - Check vLLM server logs for details")
        print("  - May need manual investigation")

    # Save error list for processing
    error_list_file = file_path.parent / f"errors_{file_path.stem}.json"
    with open(error_list_file, "w") as f:
        json.dump({
            "summary": {
                "total_turns": total_turns,
                "total_errors": total_errors,
                "error_rate": total_errors/total_turns if total_turns > 0 else 0
            },
            "errors": error_types
        }, f, indent=2)

    print(f"\n💾 Error details saved to: {error_list_file}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Analyze errors in responses")
    parser.add_argument("--input", default="data/strong_responses.jsonl",
                       help="Input file to analyze")
    parser.add_argument("--role", default="strong", choices=["weak", "strong"],
                       help="Model role")

    args = parser.parse_args()
    analyze_errors(Path(args.input), args.role)