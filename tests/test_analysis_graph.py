"""Day 4 inside the graph: skills, demand and confidence run once, in order, on the relevant postings only."""
import copy
import json
from datetime import datetime, timezone

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout.graph import build_graph
from scout.nodes import ScoutNodes
from scout.schemas import ClarityCheck, SearchPlan
from tests.fakes import FakeLLM, empty, make_fake_search_tool, make_posting, make_settings, ok_postings, verdicts_for

CLOCK = lambda: datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)  # noqa: E731
PLAN = SearchPlan(country_code="in", title_variants=["software engineer"], where="Bangalore",
                  max_days_old=30, target_postings=50)
PAD = " Join a friendly team with a good workplace and room to grow."


def clear(text: str) -> ClarityCheck:
    return ClarityCheck(is_clear=True, questions=[], role="Software Engineer", location="Bangalore, India")


def needs_answer(text: str) -> ClarityCheck:
    if "Clarification so far" in text:
        return clear(text)
    return ClarityCheck(is_clear=False, questions=["Which kind of engineer?"], role="Engineer", location="Bangalore")


def job(i, text, title="Software Engineer", company=None, **kw):
    row = make_posting(i, title=title, company=company, description=text + PAD, **kw)
    row["created"] = "2026-12-10T00:00:00Z"
    return row


def batch():
    engineers = [job(i, "python and sql" if i < 4 else "python and docker, strong communication skills",
                     company="Acme Pvt Ltd" if i % 2 == 0 else "ACME Private Limited") for i in range(6)]
    chefs = [job(50 + i, "java and kubernetes", title="Pastry Chef", company="ChefCo") for i in range(4)]
    return engineers + chefs


def run(rows_or_fn, llm=None, thread="a1", clock=CLOCK, settings=None):
    handler = rows_or_fn if callable(rows_or_fn) else (lambda n, a: ok_postings([dict(r) for r in rows_or_fn]))
    tool, calls = make_fake_search_tool(handler)
    graph = build_graph(llm=llm or FakeLLM(clear, plan=PLAN), search_tool=tool, checkpointer=MemorySaver(),
                        settings=settings or make_settings(), clock=clock)
    cfg = {"configurable": {"thread_id": thread}}
    order = []
    for update in graph.stream({"role": "Software Engineer", "location": "Bangalore"}, cfg, stream_mode="updates"):
        order.extend(update.keys())
    return order, graph.get_state(cfg).values, graph, cfg, calls


# ----------------------------------------------------------------------------- topology and order
def test_new_nodes_form_a_chain_between_salary_and_preview():
    graph = build_graph(llm=object(), search_tool=object(), checkpointer=MemorySaver(), settings=make_settings())
    edges = {(e.source, e.target, e.conditional) for e in graph.get_graph().edges}
    chain = ["analyse_salary", "analyse_skills", "analyse_demand", "assign_confidence", "preview"]
    for a, b in zip(chain, chain[1:]):
        assert (a, b, False) in edges


def test_each_analysis_runs_once_in_order_after_relevance():
    order, values, *_ = run(batch())
    chain = ["filter_relevance", "analyse_salary", "analyse_skills", "analyse_demand", "assign_confidence", "preview"]
    assert [n for n in order if n in chain] == chain and order[-2:] == ["preview", "write_brief"]
    assert all(order.count(n) == 1 for n in chain)
    assert all(k in values for k in ("skill_analysis", "demand_analysis", "confidence_tags", "relevance_stats"))


def test_analyses_wait_for_the_broaden_loop_to_finish():
    def handler(n, args):
        rows = batch()
        return ok_postings(rows[:3] if n == 1 else [dict(r, id=f"r{n}{r['id']}") for r in rows])
    order, values, *_ = run(handler)
    assert values["retry_count"] == 1
    for name in ("analyse_skills", "analyse_demand", "assign_confidence"):
        assert order.count(name) == 1 and order.index("broaden") < order.index(name)


# ----------------------------------------------------------------------------- scope
def test_only_relevant_postings_are_analysed_but_originals_are_kept():
    rows = batch()
    before = copy.deepcopy(rows)
    _, values, *_ = run(rows)
    assert len(values["postings"]) == 10 and len(values["relevant_postings"]) == 6
    skills = {s["id"]: s["count"] for s in values["skill_analysis"]["technical"]}
    assert skills == {"python": 6, "sql": 4, "docker": 2}           # java / kubernetes came only from excluded chefs
    assert values["skill_analysis"]["relevant_postings"] == 6
    demand = values["demand_analysis"]
    assert demand["relevant_postings"] == 6
    assert [(e["name"], e["count"]) for e in demand["employers"]] == [("ACME Private Limited", 6)]  # tie -> alphabetical
    assert demand["employers"][0]["variants"] == {"ACME Private Limited": 3, "Acme Pvt Ltd": 3}
    strip = lambda d: {k: v for k, v in d.items() if k != "source_country"}  # noqa: E731  (stamped by the tool)
    originals = {r["id"]: strip(r) for r in before}
    for key in ("postings", "relevant_postings"):
        assert all(strip(p) == originals[p["id"]] for p in values[key])  # no field of any posting was changed


def test_cached_files_from_other_searches_are_never_mixed_in(tmp_path):
    settings = make_settings(cache_dir=tmp_path)
    decoy = [job(900 + i, "rust programming and haskell", company="Decoy Corp") for i in range(5)]
    (tmp_path / "other_search.json").write_text(json.dumps({"postings": decoy, "results": decoy}))
    _, values, *_ = run(batch(), settings=settings)
    names = {s["name"] for s in values["skill_analysis"]["technical"] + values["skill_analysis"]["soft"]}
    assert "Rust" not in names
    assert all(e["key"] != "decoy" for e in values["demand_analysis"]["employers"])
    assert values["skill_analysis"]["relevant_postings"] == 6


def test_demand_uses_the_search_plans_window_and_the_injected_clock():
    _, values, *_ = run(batch())
    d = values["demand_analysis"]
    assert d["as_of"] == "2026-12-14" and d["typical_age_days"] == 4.0
    assert [w["days"] for w in d["windows"]] == [7, 14, 30]        # plan says last 30 days
    later = lambda: datetime(2027, 2, 1, tzinfo=timezone.utc)  # noqa: E731
    assert run(batch(), clock=later, thread="a2")[1]["demand_analysis"]["typical_age_days"] == 53.0


def test_truncated_sample_is_flagged_from_adzuna_totals():
    def handler(n, args):
        out = ok_postings(batch())
        out["total_count"] = 500
        return out
    _, values, *_ = run(handler)
    d = values["demand_analysis"]
    assert d["sample_truncated"] is True and d["total_available"] == 500 and d["fetched_postings"] == 10
    assert all(w["lower_bound"] for w in d["windows"])


# ----------------------------------------------------------------------------- no LLM, deterministic
class ForbiddenLLM:
    def __getattr__(self, name):
        raise AssertionError(f"the LLM must not be used by the analysis nodes (touched .{name})")


def test_analysis_nodes_run_with_a_llm_that_forbids_any_use():
    nodes = ScoutNodes(ForbiddenLLM(), search_tool=object(), settings=make_settings(), clock=CLOCK)
    state = {"relevant_postings": batch()[:6], "postings": batch(), "search_plan": {"max_days_old": 30},
             "total_available": 10}
    state.update(nodes.analyse_salary(state))
    state.update(nodes.analyse_skills(state))
    state.update(nodes.analyse_demand(state))
    out = nodes.assign_confidence(state)
    assert "confidence_tags" in out and "volume" in out["confidence_tags"]


def test_analysis_adds_no_llm_calls():
    class Counting(FakeLLM):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.structured = 0
            self.bound = 0

        def with_structured_output(self, schema):
            self.structured += 1
            return super().with_structured_output(schema)

        def bind_tools(self, tools):
            self.bound += 1
            return super().bind_tools(tools)

    llm = Counting(clear, plan=PLAN)
    run(batch(), llm=llm)
    assert (llm.structured, llm.bound) == (2, 1)  # clarity check + search plan, and one tool-calling step. Nothing else.


def test_identical_inputs_give_identical_reports():
    a = run(batch(), thread="d1")[1]
    b = run(batch(), thread="d2")[1]
    for key in ("skill_analysis", "demand_analysis", "confidence_tags", "report_markdown"):
        assert a[key] == b[key]


# ----------------------------------------------------------------------------- the report
def test_report_has_the_new_sections_and_not_the_old_duplicate_lines():
    _, values, *_ = run(batch())
    report = values["report_markdown"]
    for heading in ("## Market demand", "## Salary analysis", "## Skills in demand", "## Confidence", "## Sample titles", "## Run notes"):
        assert heading in report, heading
    assert report.index("## Market demand") < report.index("## Salary analysis") < report.index("## Skills in demand") \
        < report.index("## Confidence") < report.index("## Sample titles")
    assert "## Top employers" not in report and "Median posting age" not in report  # replaced, not duplicated
    assert "lower-bound" in report.lower() and "snippet" in report
    assert "at least 6 of 6 postings (at least 100.0%)" in report                      # Python
    assert "listed as: ACME Private Limited x3; Acme Pvt Ltd x3" in report              # traceable original spellings
    assert "Working arrangement (remote, hybrid, on-site): Not provided by Adzuna's fields; not inferred." in report
    assert "typical (middle) age" in report and "Confidence:" in report


def test_snippet_truncation_is_disclosed_in_the_report():
    rows = [make_posting(i, title="Software Engineer", description=("python and sql " * 60)[:500]) for i in range(8)]
    for r in rows:
        r["created"] = "2026-12-10T00:00:00Z"
    _, values, *_ = run(rows)
    assert "8 of 8 descriptions are exactly 500 characters long, which indicates truncation" in values["report_markdown"]
    assert values["confidence_tags"]["skills"]["level"] in ("Low", "Medium")


def test_unverified_relevance_lowers_confidence_in_the_graph(monkeypatch):
    from scout import llm as llm_module
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)

    def boom(text):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    rows = [job(i, "python and sql") for i in range(30)] + [job(100 + i, "python and sql", title="Software Tester") for i in range(10)]
    _, values, *_ = run(rows, llm=FakeLLM(clear, plan=PLAN, relevance=boom))
    stats = values["relevance_stats"]
    assert stats["kept_unverified"] == 10 and stats["relevant"] == 40
    vol = values["confidence_tags"]["volume"]
    assert vol["n"] == 40 and vol["level"] == "Medium"                # would be High at n=40
    assert any("without a successful title check" in r for r in vol["reasons"])


def test_the_one_word_reserved_for_salary_does_not_appear_when_salary_is_withheld():
    _, values, *_ = run(batch())  # no salaries at all
    assert values["salary_analysis"]["status"] == "no_salary_data"
    assert "median" not in values["report_markdown"]


# ----------------------------------------------------------------------------- other paths
def test_failed_runs_have_no_day4_analysis():
    tool, _ = make_fake_search_tool(lambda n, a: empty())
    graph = build_graph(llm=FakeLLM(clear, plan=PLAN), search_tool=tool, checkpointer=MemorySaver(),
                        settings=make_settings(), clock=CLOCK)
    result = graph.invoke({"role": "Software Engineer", "location": "Bangalore"}, {"configurable": {"thread_id": "f"}})
    assert "Could not produce a market brief" in result["report_markdown"]
    for key in ("skill_analysis", "demand_analysis", "confidence_tags"):
        assert key not in result


def test_analysis_runs_after_a_clarification_pause():
    tool, _ = make_fake_search_tool(lambda n, a: ok_postings(batch()))
    graph = build_graph(llm=FakeLLM(needs_answer, plan=PLAN), search_tool=tool, checkpointer=MemorySaver(),
                        settings=make_settings(), clock=CLOCK)
    cfg = {"configurable": {"thread_id": "c"}}
    paused = graph.invoke({"role": "Engineer", "location": "Bangalore"}, cfg)
    assert "__interrupt__" in paused and "skill_analysis" not in paused
    final = graph.invoke(Command(resume="Software engineer"), cfg)
    assert final["skill_analysis"]["status"] == "available" and "confidence_tags" in final


def test_default_clock_is_the_real_clock():
    tool, _ = make_fake_search_tool(lambda n, a: ok_postings(batch()))
    graph = build_graph(llm=FakeLLM(clear, plan=PLAN), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result = graph.invoke({"role": "Software Engineer", "location": "Bangalore"}, {"configurable": {"thread_id": "k"}})
    assert result["demand_analysis"]["as_of"] == datetime.now(timezone.utc).date().isoformat()


@pytest.mark.parametrize("name", ["analyse_skills", "analyse_demand", "assign_confidence"])
def test_nodes_tolerate_an_empty_state(name):
    nodes = ScoutNodes(ForbiddenLLM(), search_tool=object(), settings=make_settings(), clock=CLOCK)
    out = getattr(nodes, name)({})
    assert out["run_notes"]


def test_report_heading_is_a_day_4_market_snapshot():
    _, values, *_ = run(batch())
    first = values["report_markdown"].splitlines()[0]
    assert first == "# Market snapshot (Day 4 analysis): Software Engineer, Bangalore, India"
    assert "Day 1" not in values["report_markdown"]
