"""Command-line runner that handles the clarification pause.

Usage (from the project root):
    python -m scout.cli "Data Analyst" "Bangalore"
    python -m scout.cli "Engineer" "Texas"
    python -m scout.cli --diagram
"""
import argparse
import sys
import uuid

from langgraph.types import Command

from .errors import ConfigError, LLMOutputError, LLMQuotaError
from .graph import build_graph, mermaid


def run(role: str, location: str, details: str = "", input_fn=input, graph=None) -> dict:
    graph = graph or build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run
    result = graph.invoke({"role": role, "location": location, "details": details}, config)

    # While the graph is paused, show the questions, collect answers, and resume the SAME thread.
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print("\nThe agent needs clarification:")
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
        answer = input_fn("Your answer: ")
        result = graph.invoke(Command(resume=answer), config)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout agent")
    parser.add_argument("role", nargs="?", help="e.g. 'Data Analyst'")
    parser.add_argument("location", nargs="?", help="e.g. 'Bangalore'")
    parser.add_argument("--details", default="", help="optional: seniority, remote/on-site, currency")
    parser.add_argument("--diagram", action="store_true", help="print the graph as a Mermaid diagram and exit")
    args = parser.parse_args()

    if args.diagram:
        print(mermaid())
        return 0
    if not args.role or not args.location:
        parser.error("role and location are required (or use --diagram)")

    try:
        result = run(args.role, args.location, args.details)
    except ConfigError as exc:
        print(f"Setup problem: {exc}")
        return 2
    except LLMQuotaError as exc:
        print(f"LLM quota problem: {exc}")
        return 3
    except LLMOutputError as exc:
        print(f"LLM output problem: {exc}")
        return 4
    print("\n" + result.get("report_markdown", "(no report produced)"))
    return 1 if result.get("fatal_error") else 0


if __name__ == "__main__":
    sys.exit(main())
