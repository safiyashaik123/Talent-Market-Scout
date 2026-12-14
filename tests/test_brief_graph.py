"""The write_brief node inside the real graph."""
import json
from langgraph.types import Command

from scout import nodes as nodes_module
from tests.brief_fixture import CLOCK, engineer_check, fixture_postings, make_graph, run_state
from tests.fakes import FakeLLM, ok_postings, empty


def test_write_brief_is_last_after_preview():
    graph, _ = make_graph()
    seen = [n for chunk in graph.stream({"role": "Data Analyst", "location": "Bangalore"},
                                        {"configurable": {"thread_id": "o"}}, stream_mode="updates") for n in chunk]
    assert seen[-2:] == ["preview", "write_brief"]


def test_successful_run_has_brief_and_unchanged_report():
    st = run_state()
    assert st["brief"]["status"] == "ok" and st["brief_markdown"].startswith("# ")
    assert st["brief"]["generated_at"] == "2026-12-14T09:00:00Z"
    assert "## Salary analysis" in st["report_markdown"] and "Hiring outlook" not in st["report_markdown"]


def test_failed_path_still_writes_a_brief():
    graph, _ = make_graph(handler=lambda n, a: empty())
    st = graph.invoke({"role": "Data Analyst", "location": "Bangalore"}, {"configurable": {"thread_id": "f"}})
    assert st["brief"]["status"] == "failed" and st["brief"]["failure_reason"]
    assert "could not be produced" in st["brief_markdown"]


def test_clarification_questions_and_answers_are_recorded():
    graph, _ = make_graph(check=engineer_check)
    cfg = {"configurable": {"thread_id": "c"}}
    r = graph.invoke({"role": "Engineer", "location": "Texas"}, cfg)
    assert r.get("__interrupt__")
    st = graph.invoke(Command(resume="Software engineer in Austin"), cfg)
    rounds = st["brief"]["run_notes"]["questions_asked"]
    assert len(rounds) == 1 and "Which kind of engineer?" in rounds[0]["questions"]
    assert rounds[0]["answer"] == "Software engineer in Austin"


def test_partial_fetch_failure_is_visible_and_changes_no_numbers():
    rows = fixture_postings()
    from tests.brief_fixture import PLAN
    plan = PLAN.model_copy(update={"title_variants": ["data analyst", "business analyst"]})
    control = run_state(plan=plan, thread="ctl")

    def handler(n, a):
        if n == 1:
            return {"postings": [], "total_count": 0, "pages_fetched": 0,
                    "error": "Network down key=SECRETKEY123", "error_type": "network"}
        return ok_postings([dict(r) for r in rows])
    st = run_state(plan=plan, handler=handler, thread="part")
    dq = st["brief"]["data_quality"]
    assert dq["partial_fetch_failure"] and dq["fetch_errors"] and dq["warnings"]
    assert "SECRETKEY123" not in json.dumps(st["brief"]) and "SECRETKEY123" not in st["brief_markdown"]
    assert "Data quality" in st["brief_markdown"]
    assert st["brief"]["status"] == "ok"
    assert not control["brief"]["data_quality"]["partial_fetch_failure"]


def test_brief_error_keeps_the_report(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("kaput")
    monkeypatch.setattr(nodes_module, "build_brief", boom)
    st = run_state(thread="err")
    assert st["brief_error"].startswith("RuntimeError") and not st.get("brief")
    assert "## Salary analysis" in st["report_markdown"]


def test_over_200_postings_run():
    st = run_state(rows=fixture_postings(450), thread="big2")
    assert st["brief"]["run_notes"]["search"]["relevant"] >= 200


def test_brief_modules_do_not_use_an_llm():
    import re
    import scout.brief as b
    import scout.brief_schemas as bs
    for mod in (b, bs):
        src = open(mod.__file__, encoding="utf-8").read()
        assert not re.search(r"^\s*(from|import)\s+(langchain|langgraph|google|scout\.llm|\.llm)", src, re.M), mod.__name__
        assert "invoke(" not in src


def test_aggregate_only_flag_reaches_the_node():
    st = run_state(aggregate_only=True, thread="a")
    assert st["brief"]["detail_level"] == "aggregate_only" and "zzid" not in json.dumps(st["brief"])
