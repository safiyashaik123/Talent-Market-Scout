"""Shared fixtures for the Day 5 brief tests. All data here is invented and used only in tests."""
from datetime import datetime, timezone

from langgraph.checkpoint.memory import MemorySaver

from scout.graph import build_graph
from scout.schemas import ClarityCheck, SearchPlan
from tests.fakes import FakeLLM, make_fake_search_tool, make_posting, make_settings, ok_postings

CLOCK = lambda: datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)  # noqa: E731
PLAN = SearchPlan(country_code="in", title_variants=["data analyst"], where="Bangalore", max_days_old=30, target_postings=50)

# Distinctive strings that must never appear in an aggregate-only brief.
LEAK_TOKENS = ["zzid", "Zork", "ZORK", "Globex", "Initech", "Hooli", "Umbrella", "example.test", "KoramangalaZZ",
               "SECRETDESC", "Senior Data Analyst", "9,876,543", "9876543"]

_SNIPS = [
    "Looking for a data analyst skilled in SQL, excel and Power BI to build dashboards. Strong communication skills. SECRETDESC",
    "Python and pandas for analysis; Tableau reporting; experience with AWS preferred and stakeholder management. SECRETDESC",
    "You will excel in a fast-paced team. Work with Snowflake, dbt and Python. Knowledge of statistics and A/B testing. SECRETDESC",
]
_COMPANIES = ["Zork Analytics Pvt Ltd", "ZORK ANALYTICS PRIVATE LIMITED", "Globex Corp", "Initech", "Confidential",
              "Umbrella Ltd", "Hooli"]


def fixture_postings(n: int = 60) -> list[dict]:
    rows = []
    for i in range(n):
        text = (_SNIPS[i % 3] + " ") * 5
        row = make_posting(i, title=["Data Analyst", "Senior Data Analyst", "Data Analyst"][i % 3],
                           company=_COMPANIES[i % 7], description=text[:500],
                           salary_min=400000 + i * 1000 if i % 2 == 0 else None,
                           salary_max=700000 + i * 1000 if i % 2 == 0 else None)
        row["id"] = f"zzid{i}"
        row["created"] = f"2026-12-{1 + i % 13:02d}T00:00:00Z"
        row["url"] = f"https://example.test/job/ZZ{i}"
        row["location"] = f"KoramangalaZZ {i}"
        row["contract_time"] = "full_time" if i % 3 == 0 else ""
        rows.append(row)
    for j in range(3):  # Adzuna-predicted salaries: must never appear as a range in aggregate-only output
        row = make_posting(900 + j, title="Data Analyst", company="Hooli", description=_SNIPS[0] * 3,
                           salary_min=9_876_543, salary_max=9_876_543 + j + 1, predicted=True)
        row["id"] = f"zzid{900 + j}"
        row["created"] = "2026-12-12T00:00:00Z"
        row["url"] = f"https://example.test/job/ZZ{900 + j}"
        rows.append(row)
    return rows


def clear_check(text: str) -> ClarityCheck:
    return ClarityCheck(is_clear=True, questions=[], role="Data Analyst", location="Bangalore, India",
                        assumptions=["Treated Bangalore as the city of Bengaluru."])


def engineer_check(text: str) -> ClarityCheck:
    if "Clarification so far" in text:
        return ClarityCheck(is_clear=True, questions=[], role="Software Engineer", location="Austin, Texas, USA")
    return ClarityCheck(is_clear=False, questions=["Which kind of engineer?", "Whole Texas or one city?"],
                        role="Engineer", location="Texas")


def make_graph(rows=None, handler=None, check=clear_check, plan=PLAN, clock=CLOCK, llm=None, settings=None):
    rows = fixture_postings() if rows is None else rows
    handler = handler or (lambda n, a: ok_postings([dict(r, ) for r in rows]))
    tool, calls = make_fake_search_tool(handler)
    kwargs = {"clock": clock} if clock is not None else {}
    graph = build_graph(llm=llm or FakeLLM(check, plan=plan), search_tool=tool, checkpointer=MemorySaver(),
                        settings=settings or make_settings(min_postings=20), **kwargs)
    return graph, calls


def run_state(aggregate_only=False, thread="t", **kw) -> dict:
    graph, _ = make_graph(**kw)
    return graph.invoke({"role": "Data Analyst", "location": "Bangalore", "aggregate_only": aggregate_only},
                        {"configurable": {"thread_id": thread}})


def strings_in(obj):
    """Every string value (and dict key) inside a JSON-like structure."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from strings_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings_in(v)
