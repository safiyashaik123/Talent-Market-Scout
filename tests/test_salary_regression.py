"""Regression proof that the salary analysis behaves exactly as it did at commit ee32365.

The golden files in tests/golden/ were generated from the UNMODIFIED salary code, before any Day 4
change. They cover three layers:
  * salary_unit.json     : `analyse_salary(...)` output for a fixed set of postings, four countries
  * salary_markdown.txt  : the exact Markdown lines `markdown_section(...)` produces for those results
  * salary_graph.json    : the salary analysis, run note and report section of a full graph run

If a later change alters a salary number, a bucket, a note or a word of the salary report section, one of
these tests fails. To regenerate (only when a salary change is intended and reviewed):
    python -m tests.test_salary_regression --write
"""
import json
import sys
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver

from scout import salary
from scout.graph import build_graph
from scout.schemas import ClarityCheck, SearchPlan
from tests.fakes import FakeLLM, make_fake_search_tool, make_posting, make_settings, ok_postings

GOLDEN = Path(__file__).parent / "golden"
COUNTRIES = ("in", "us", "gb", "xx")


def golden_postings() -> list[dict]:
    """A fixed set that exercises every salary bucket. Nothing random, nothing time-dependent."""
    posts: list[dict] = []
    n = 0

    def add(**kw):
        nonlocal n
        n += 1
        posts.append(make_posting(n, title="Data Analyst", **kw))

    for lo, hi in [(50000, 70000), (60000, 80000), (70000, 90000), (80000, 100000), (90000, 110000),
                   (100000, 120000), (65000, 75000)]:
        add(salary_min=lo, salary_max=hi, source_country="in")           # eligible (in)
    for lo, hi in [(1_000_000, 2_000_000), (900_000, 1_100_000), (700_000, 700_000)]:
        add(salary_min=lo, salary_max=hi, predicted=True, source_country="in")  # predicted
    add(source_country="in")                                             # no salary
    add(salary_min=50000, source_country="in")                           # incomplete
    add(salary_max=50000, source_country="in")                           # incomplete
    add(salary_min=-5, salary_max=10, source_country="in")               # invalid
    add(salary_min="abc", salary_max=10, source_country="in")            # invalid
    add(salary_min=90000, salary_max=40000, source_country="in")         # reversed
    bad = make_posting(900, title="Data Analyst", salary_min=1, salary_max=2, source_country="in")
    bad["salary_is_predicted"] = None                                    # unreadable predicted flag
    posts.append(bad)
    for lo, hi in [(60000, 90000), (70000, 100000), (80000, 110000), (90000, 120000), (100000, 130000)]:
        add(salary_min=lo, salary_max=hi, source_country="us")           # eligible (us)
    add(salary_min=150000, salary_max=250000, predicted=True, source_country="us")
    add(salary_min=30000, salary_max=40000, source_country="gb")         # a country with too few salaries
    add(salary_min=30000, salary_max=40000, source_country="")           # no recorded country
    return posts


def golden_unit_output() -> dict:
    postings = golden_postings()
    return {c: salary.analyse_salary(postings, c).model_dump(mode="json") for c in COUNTRIES}


def golden_markdown() -> str:
    postings = golden_postings()
    blocks = []
    for c in COUNTRIES:
        blocks.append(f"### country={c}")
        blocks.append("\n".join(salary.markdown_section(salary.analyse_salary(postings, c))))
        blocks.append(salary.summary_line(salary.analyse_salary(postings, c)))
    return "\n".join(blocks) + "\n"


def _clear(text: str) -> ClarityCheck:
    return ClarityCheck(is_clear=True, questions=[], role="Data Analyst", location="Bangalore, India")


def _salary_section(report: str) -> str:
    start = report.index("## Salary analysis")
    end = report.find("\n## ", start + 1)
    return report[start:] if end == -1 else report[start:end]


def golden_graph_output() -> dict:
    """A full graph run. Deliberately does not pass any Day 4 argument, so it also runs on the old code."""
    plan = SearchPlan(country_code="in", title_variants=["data analyst"], where="Bangalore",
                      max_days_old=30, target_postings=50)
    batch = [p for p in golden_postings() if p["id"] != "id900"]
    tool, _ = make_fake_search_tool(lambda n, a: ok_postings([dict(p) for p in batch]))
    graph = build_graph(llm=FakeLLM(_clear, plan=plan), search_tool=tool, checkpointer=MemorySaver(),
                        settings=make_settings())
    cfg = {"configurable": {"thread_id": "golden"}}
    graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, cfg)
    values = graph.get_state(cfg).values
    return {
        "salary_analysis": json.loads(json.dumps(values["salary_analysis"], sort_keys=True)),
        "salary_run_note": [n for n in values["run_notes"] if n.startswith("Salary analysis")],
        "report_salary_section": _salary_section(values["report_markdown"]),
    }


def _load(name: str):
    text = (GOLDEN / name).read_text(encoding="utf-8")
    return json.loads(text) if name.endswith(".json") else text


def _canon(obj) -> dict:
    return json.loads(json.dumps(obj, sort_keys=True))


def test_salary_analysis_output_is_unchanged():
    assert _canon(golden_unit_output()) == _load("salary_unit.json")


def test_salary_markdown_is_unchanged():
    assert golden_markdown() == _load("salary_markdown.txt")


def test_salary_in_a_full_graph_run_is_unchanged():
    assert _canon(golden_graph_output()) == _load("salary_graph.json")


def test_golden_files_really_cover_every_bucket():
    """Guards the guard: a golden set that missed a bucket would prove less than it appears to."""
    counts = salary.analyse_salary(golden_postings(), "in").counts.model_dump()
    for bucket in ("eligible", "predicted", "no_salary", "incomplete", "invalid", "reversed",
                   "unknown_predicted_flag", "other_country", "country_unknown"):
        assert counts[bucket] > 0, bucket
    assert salary.analyse_salary(golden_postings(), "xx").status == "currency_unknown"
    assert salary.analyse_salary(golden_postings(), "us").status == "available"
    assert salary.analyse_salary(golden_postings(), "gb").status == "insufficient_sample"


if __name__ == "__main__":  # pragma: no cover - generator, run once against the unmodified code
    if "--write" not in sys.argv:
        raise SystemExit("pass --write to (re)generate the golden files")
    GOLDEN.mkdir(exist_ok=True)
    (GOLDEN / "salary_unit.json").write_text(json.dumps(_canon(golden_unit_output()), indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8")
    (GOLDEN / "salary_markdown.txt").write_text(golden_markdown(), encoding="utf-8")
    (GOLDEN / "salary_graph.json").write_text(json.dumps(_canon(golden_graph_output()), indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")
    print("golden files written to", GOLDEN)
