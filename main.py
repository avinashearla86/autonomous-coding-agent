"""
main.py
CLI entry point.

Usage:
    python main.py "Scrape Amazon prices and generate a bar chart"
"""

import sys
import json
from dotenv import load_dotenv
from agent import CodingAgent

load_dotenv()


def main():
    if len(sys.argv) < 2:
        print('Usage: python main.py "<task description>"')
        sys.exit(1)

    task = " ".join(sys.argv[1:])
    print(f"Task: {task}\n{'-'*60}")

    agent = CodingAgent(max_attempts=3)
    try:
        final_state = agent.run(task)
    finally:
        agent.close()

    for step in final_state["history"]:
        status = "TIMED OUT" if step["timed_out"] else f"exit_code={step['exit_code']}"
        print(f"\nAttempt {step['attempt']} ({status})")
        if step["stdout"]:
            print(f"  stdout:\n    " + step["stdout"].replace("\n", "\n    "))
        if step["stderr"]:
            print(f"  stderr:\n    " + step["stderr"].replace("\n", "\n    "))
        verdict = "PASS" if step.get("judged_success") else "FAIL"
        print(f"  judged: {verdict} — {step.get('judge_reason', '')}")

    print(f"\n{'-'*60}")
    print(final_state["final_message"])
    if final_state["execution"] and final_state["execution"].files_written:
        print("\nFiles saved to ./agent_outputs/:")
        for f in final_state["execution"].files_written:
            print(f"  {f}")
    print(f"\nFinal code:\n{final_state['code']}")


if __name__ == "__main__":
    main()