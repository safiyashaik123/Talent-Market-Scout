"""Command-line runner that handles the clarification pause and writes the brief.

Usage (from the project root):
    python -m scout.cli "Data Analyst" "Bangalore"
    python -m scout.cli "Engineer" "Texas"
    python -m scout.cli "Engineer" "Texas" --answer "Software engineer" --answer "Austin"
    python -m scout.cli "Data Analyst" "Bangalore" --out output/data-analyst --aggregate-only
    python -m scout.cli --diagram

--out DIR           also write DIR/brief.json and DIR/brief.md
--answer TEXT       answer a clarifying question without typing (repeat once per round, in order)
--aggregate-only    brief without listing-level detail (use this for anything you publish)
"""
import argparse
import sys
import uuid

from langgraph.types import Command

from .brief import check_out_dir, write_brief_files
from .errors import ConfigError, LLMOutputError, LLMQuotaError
from .graph import build_graph, mermaid


class ClarificationNeeded(Exception):
    """The agent asked a question, there was no --answer left and no terminal to ask."""


def run(role: str, location: str, details: str = "", input_fn=input, graph=None,
        answers: list[str] | None = None, aggregate_only: bool = False) -> dict:
    graph = graph or build_graph()
    pending = list(answers or [])
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}  # one thread per run
    result = graph.invoke(
        {"role": role, "location": location, "details": details, "aggregate_only": aggregate_only}, config
    )

    # While the graph is paused, show the questions, collect answers, and resume the SAME thread.
    while result.get("__interrupt__"):
        payload = result["__interrupt__"][0].value
        print("\nThe agent needs clarification:")
        for i, q in enumerate(payload["questions"], 1):
            print(f"  {i}. {q}")
        if pending:
            answer = pending.pop(0)
            print(f"Your answer (from --answer): {answer}")
        else:
            try:
                answer = input_fn("Your answer: ")
            except EOFError as exc:
                raise ClarificationNeeded(
                    "The agent asked a question but no answer was given. Pass --answer 'text' (once per question round)."
                ) from exc
        result = graph.invoke(Command(resume=answer), config)
    return result


def _utf8_stdout() -> None:
    """Windows consoles often use a legacy code page; never crash while printing a company name."""
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout agent")
    parser.add_argument("role", nargs="?", help="e.g. 'Data Analyst'")
    parser.add_argument("location", nargs="?", help="e.g. 'Bangalore'")
    parser.add_argument("--details", default="", help="optional: seniority, remote/on-site, currency")
    parser.add_argument("--out", help="folder to write brief.json and brief.md into")
    parser.add_argument("--answer", action="append", default=[], help="answer to a clarifying question (repeatable)")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="omit listing-level detail from the brief (for public samples)")
    parser.add_argument("--diagram", action="store_true", help="print the graph as a Mermaid diagram and exit")
    args = parser.parse_args(argv)
    _utf8_stdout()

    if args.diagram:
        print(mermaid())
        return 0
    if not args.role or not args.location:
        parser.error("role and location are required (or use --diagram)")
    if args.out:
        try:
            check_out_dir(args.out, args.aggregate_only)  # before any API call is spent
        except ValueError as exc:
            print(f"Output folder problem: {exc}")
            return 2

    try:
        result = run(args.role, args.location, args.details, answers=args.answer, aggregate_only=args.aggregate_only)
    except ConfigError as exc:
        print(f"Setup problem: {exc}")
        return 2
    except LLMQuotaError as exc:
        print(f"LLM quota problem: {exc}")
        return 3
    except LLMOutputError as exc:
        print(f"LLM output problem: {exc}")
        return 4
    except ClarificationNeeded as exc:
        print(f"Clarification needed: {exc}")
        return 5

    if result.get("brief_markdown"):
        print("\n" + result["brief_markdown"])
    else:  # the brief could not be built; the analysis report is still valid
        print("\n" + result.get("report_markdown", "(no report produced)"))
        print(f"\nThe brief could not be built: {result.get('brief_error', 'unknown error')}")
    if args.out:
        if result.get("brief") and result.get("brief_markdown"):
            for path in write_brief_files(args.out, result["brief"], result["brief_markdown"]):
                print(f"Wrote {path}")
        else:
            print("No brief files were written.")
            return 6
    return 1 if result.get("fatal_error") else 0


if __name__ == "__main__":
    sys.exit(main())
