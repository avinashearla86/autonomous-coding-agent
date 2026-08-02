"""
main.py
CLI entry point.

Usage:
    python main.py "generate a bar chart of some numbers"
    python main.py "scrape book titles from books.toscrape.com" --network
    python main.py "scrape book prices from books.toscrape.com" --network --currency USD
"""

import argparse
from dotenv import load_dotenv
from agent import CodingAgent

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Autonomous coding agent")
    parser.add_argument("task", help="Plain-English task description")
    parser.add_argument(
        "--network", action="store_true",
        help="Allow network access inside the sandbox (needed for scraping/API tasks)"
    )
    parser.add_argument(
        "--max-attempts", type=int, default=3,
        help="Max generate/execute/repair attempts before giving up (default: 3)"
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Sandbox execution timeout in seconds (default: 30, or 90 if --network is set — "
             "bulk scraping/API tasks need more wall-clock time than local compute tasks)"
    )
    parser.add_argument(
        "--currency", type=str, default="INR",
        help="Default currency to convert scraped/reported prices to (default: INR). "
             "Only applies when --network is set, since conversion needs an API call."
    )
    args = parser.parse_args()
    timeout_seconds = args.timeout if args.timeout is not None else (90 if args.network else 30)

    print(f"Task: {args.task}\n{'-'*60}")
    if args.network:
        print(f"(network access enabled, timeout={timeout_seconds}s, currency={args.currency})\n" + "-" * 60)

    agent = CodingAgent(
        max_attempts=args.max_attempts,
        network=args.network,
        timeout_seconds=timeout_seconds,
        currency=args.currency,
    )
    try:
        final_state = agent.run(args.task)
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