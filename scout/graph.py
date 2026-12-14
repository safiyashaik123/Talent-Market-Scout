"""Assembles the StateGraph. Read this file first to understand the whole agent."""
from datetime import datetime
from typing import Any, Callable

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .adzuna_client import AdzunaClient
from .config import Settings, get_settings
from .llm import get_llm
from .nodes import ScoutNodes
from .routing import Routers
from .state import ScoutState
from .tools import make_search_tool


def build_graph(llm: Any = None, search_tool: Any = None, checkpointer: Any = None, settings: Settings | None = None,
                clock: Callable[[], datetime] | None = None):
    settings = settings or get_settings()
    llm = llm or get_llm(settings)
    if search_tool is None:
        search_tool = make_search_tool(AdzunaClient.from_settings(settings))

    nodes = ScoutNodes(llm, search_tool, settings, clock=clock)
    route = Routers(settings)

    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("check_clarity", nodes.check_clarity)
    g.add_node("clarify", nodes.clarify)  # <- the interrupt() pause lives here
    g.add_node("plan", nodes.plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("filter_relevance", nodes.filter_relevance)  # Day 2: keep only postings that fit the role
    g.add_node("broaden", nodes.broaden)
    g.add_node("analyse_salary", nodes.analyse_salary)  # Day 2 step 2: deterministic, no LLM
    g.add_node("analyse_skills", nodes.analyse_skills)  # Day 4: deterministic, no LLM
    g.add_node("analyse_demand", nodes.analyse_demand)  # Day 4: deterministic, no LLM
    g.add_node("assign_confidence", nodes.assign_confidence)  # Day 4: deterministic, no LLM
    g.add_node("preview", nodes.preview)  # Day 2: replaced by analyse -> write_brief
    g.add_node("failed", nodes.failed)
    g.add_node("write_brief", nodes.write_brief)  # Day 5: structured brief (JSON + Markdown), deterministic

    g.add_edge(START, "intake")
    g.add_edge("intake", "check_clarity")
    g.add_conditional_edges(
        "check_clarity", route.after_clarity, {"clarify": "clarify", "plan": "plan", "failed": "failed"}
    )
    g.add_edge("clarify", "check_clarity")  # resume -> re-check with the user's answers
    g.add_conditional_edges("plan", route.after_plan, {"fetch": "fetch", "failed": "failed"})
    g.add_edge("fetch", "filter_relevance")
    g.add_conditional_edges(
        "filter_relevance", route.after_relevance, {"enough": "analyse_salary", "broaden": "broaden", "failed": "failed"}
    )
    g.add_edge("analyse_salary", "analyse_skills")
    g.add_edge("analyse_skills", "analyse_demand")
    g.add_edge("analyse_demand", "assign_confidence")
    g.add_edge("assign_confidence", "preview")
    g.add_edge("broaden", "fetch")
    g.add_edge("preview", "write_brief")
    g.add_edge("failed", "write_brief")
    g.add_edge("write_brief", END)

    # The checkpointer is what lets a paused run resume later on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())


def mermaid() -> str:
    """Mermaid diagram of the graph (for the README and the demo). Needs no API keys."""
    graph = build_graph(llm=object(), search_tool=object(), settings=get_settings())
    return graph.get_graph().draw_mermaid()
