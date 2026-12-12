"""Tests for the two routing decisions and the interrupt/resume behaviour."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from scout.graph import build_graph
from scout.schemas import ClarityCheck
from tests.fakes import FakeLLM, empty, make_fake_search_tool, make_settings, ok, ok_titles, verdicts_for


def clear_check(text: str) -> ClarityCheck:
    return ClarityCheck(is_clear=True, questions=[], role="Data Analyst", location="Bangalore, India")


def engineer_check(text: str) -> ClarityCheck:
    if "Clarification so far" in text:
        return ClarityCheck(is_clear=True, questions=[], role="Software Engineer", location="Austin, Texas, USA")
    return ClarityCheck(
        is_clear=False,
        questions=["Which kind of engineer (software, civil, mechanical)?", "Whole Texas or one city?"],
        role="Engineer", location="Texas",
    )


def never_clear(text: str) -> ClarityCheck:
    return ClarityCheck(is_clear=False, questions=["Can you be more specific?"], role="Engineer", location="Texas",
                        assumptions=["Assumed general engineering roles statewide."])


def start(graph, role, location, thread="t1"):
    cfg = {"configurable": {"thread_id": thread}}
    return graph.invoke({"role": role, "location": location}, cfg), cfg


def test_clear_request_skips_the_pause():
    tool, calls = make_fake_search_tool(lambda n, a: ok(10))
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert "__interrupt__" not in result
    assert result["clarification_rounds"] == 0
    assert len(result["postings"]) == 10
    assert "Market snapshot" in result["report_markdown"]
    assert len(calls) == 1


def test_ambiguous_request_pauses_then_resumes_on_same_thread():
    tool, calls = make_fake_search_tool(lambda n, a: ok(10))
    llm = FakeLLM(engineer_check)
    graph = build_graph(llm=llm, search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())

    paused, cfg = start(graph, "Engineer", "Texas")
    assert paused["__interrupt__"][0].value["questions"][0].startswith("Which kind of engineer")
    assert graph.get_state(cfg).next == ("clarify",)  # parked at the pause
    assert calls == []  # nothing fetched while waiting for the human

    final = graph.invoke(Command(resume="Software engineer, Austin"), cfg)
    assert "__interrupt__" not in final
    assert final["role"] == "Engineer"  # original input preserved
    assert final["resolved_role"] == "Software Engineer"
    assert final["clarification_answers"][0]["answer"] == "Software engineer, Austin"
    assert "Software engineer, Austin" in llm.clarity_prompts[-1]  # the re-check saw the answer
    assert len(final["postings"]) == 10


def test_vague_answers_stop_after_max_rounds_and_continue_with_assumptions():
    tool, _ = make_fake_search_tool(lambda n, a: ok(10))
    graph = build_graph(llm=FakeLLM(never_clear), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, cfg = start(graph, "Engineer", "Texas")
    assert "__interrupt__" in result
    result = graph.invoke(Command(resume="idk"), cfg)
    assert "__interrupt__" in result  # round 2
    result = graph.invoke(Command(resume="whatever"), cfg)
    assert "__interrupt__" not in result  # cap reached: no infinite loop
    assert result["clarification_rounds"] == 2
    assert any("Clarification limit reached" in n for n in result["run_notes"])
    assert any("Assumption:" in n for n in result["run_notes"])


def test_too_few_postings_broadens_at_most_twice_then_continues():
    # The same single posting comes back every time, so dedupe keeps the total at 1 (< min_postings=5).
    tool, calls = make_fake_search_tool(lambda n, a: ok(1, start=0))
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert result["retry_count"] == 2
    assert len(calls) == 3  # first fetch + exactly 2 retries
    assert [c["max_days_old"] for c in calls] == [30, 90, 180]
    assert calls[2]["where"] == ""  # second retry drops the location
    assert len(result["postings"]) == 1  # duplicates were removed
    assert any("Only 1 relevant postings found" in n for n in result["run_notes"])
    assert "Market snapshot" in result["report_markdown"]  # continued with what we had


def test_broadening_stops_as_soon_as_there_are_enough_postings():
    tool, calls = make_fake_search_tool(lambda n, a: ok(3, start=n * 100))  # 3, then 6
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert result["retry_count"] == 1
    assert len(result["postings"]) == 6


def test_no_postings_at_all_fails_honestly():
    tool, _ = make_fake_search_tool(lambda n, a: empty())
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert result["retry_count"] == 2
    assert "Could not produce a market brief" in result["report_markdown"]
    assert result["fatal_error"]


def test_auth_error_stops_immediately_without_retries():
    def handler(n, a):
        return {"postings": [], "total_count": 0, "pages_fetched": 0,
                "error": "Adzuna rejected the API credentials.", "error_type": "auth"}
    tool, calls = make_fake_search_tool(handler)
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert len(calls) == 1
    assert "credentials" in result["report_markdown"]


def test_unsupported_country_is_rejected_before_any_fetch():
    from scout.schemas import SearchPlan
    plan = SearchPlan(country_code="ae", title_variants=["data analyst"], where="Dubai")
    tool, calls = make_fake_search_tool(lambda n, a: ok(10))
    graph = build_graph(llm=FakeLLM(clear_check, plan=plan), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Dubai")
    assert calls == []
    assert "no job data" in result["fatal_error"]


def test_model_without_tool_call_falls_back_to_plan_titles():
    tool, calls = make_fake_search_tool(lambda n, a: ok(10))
    graph = build_graph(llm=FakeLLM(clear_check, make_tool_calls=False), search_tool=tool,
                        checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert len(calls) == 1
    assert any("made no tool call" in n for n in result["run_notes"])


def test_missing_role_asks_without_calling_the_llm():
    llm = FakeLLM(clear_check)
    tool, _ = make_fake_search_tool(lambda n, a: ok(10))
    graph = build_graph(llm=llm, search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "", "Bangalore")
    assert result["__interrupt__"][0].value["questions"] == ["What job role should I research?"]
    assert llm.clarity_prompts == []


# ------------------------------------------------------------------ Day 2, Step 1: relevance in the loop
def test_irrelevant_postings_do_not_count_toward_enough_and_trigger_broadening():
    def handler(n, args):
        if n == 1:  # 10 fetched, only 3 relevant (min_postings=5)
            return ok_titles(["Software Engineer"] * 3 + ["Pastry Chef"] * 7, start=0)
        return ok_titles(["Senior Software Engineer"] * 3, start=100)  # 3 more relevant -> 6

    tool, calls = make_fake_search_tool(handler)
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert result["retry_count"] == 1 and len(calls) == 2  # raw count (10) was ignored; relevant count (3) triggered a retry
    assert len(result["postings"]) == 13  # ALL fetched postings are kept for traceability
    assert len(result["relevant_postings"]) == 6
    assert len(result["exclusions"]) == 7
    assert all("no title or description evidence" in e["reason"] for e in result["exclusions"])
    assert any("Relevance check: kept 3 of 10" in n for n in result["run_notes"])
    assert "Market snapshot" in result["report_markdown"]


def test_all_postings_irrelevant_fails_honestly_and_keeps_originals():
    tool, calls = make_fake_search_tool(lambda n, a: ok_titles(["Pastry Chef"] * 10, start=n * 100))
    graph = build_graph(llm=FakeLLM(clear_check), search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert result["retry_count"] == 2 and len(calls) == 3  # still at most two broadenings
    assert "none were relevant" in result["report_markdown"]
    assert len(result["postings"]) == 30 and result["relevant_postings"] == []
    assert len(result["exclusions"]) == 30


def test_borderline_title_is_asked_once_even_across_retry_rounds():
    def handler(n, args):
        if n == 1:
            return ok_titles(["Software Engineer"] * 3 + ["Software Tester"], start=0)
        return ok_titles(["Software Tester"] + ["Software Engineer"] * 3, start=3)  # tester repeats; 3 new engineers

    tool, calls = make_fake_search_tool(handler)
    llm = FakeLLM(clear_check, relevance=verdicts_for(lambda t: False, reason="testing job"))
    graph = build_graph(llm=llm, search_tool=tool, checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert len(llm.relevance_prompts) == 1  # the verdict was carried in state to round 2
    assert result["relevance_verdicts"]["software tester"]["relevant"] is False
    assert len(result["relevant_postings"]) == 6
    assert any(e["title"] == "Software Tester" and "testing job" in e["reason"] for e in result["exclusions"])


def test_relevance_model_failure_does_not_crash_the_run(monkeypatch):
    from scout import llm as llm_module
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)

    def boom(text):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    tool, _ = make_fake_search_tool(lambda n, a: ok_titles(["Software Engineer"] * 4 + ["Software Tester"] * 2))
    graph = build_graph(llm=FakeLLM(clear_check, relevance=boom), search_tool=tool,
                        checkpointer=MemorySaver(), settings=make_settings())
    result, _ = start(graph, "Data Analyst", "Bangalore")
    assert len(result["relevant_postings"]) == 6  # doubtful postings kept, not silently dropped
    assert any("kept unverified" in n for n in result["run_notes"])
