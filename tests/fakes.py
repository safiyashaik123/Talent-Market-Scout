"""Fake LLM and fake jobs tool so graph behaviour can be tested without any API keys."""
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from scout.config import Settings
from scout.schemas import ClarityCheck, SearchPlan, TitleVerdict, TitleVerdicts


def make_settings(**overrides) -> Settings:
    # A fresh cache directory per call: on-disk caches (relevance verdicts) must never leak between tests.
    base = dict(
        google_api_key="x", gemini_model="fake", adzuna_app_id="x", adzuna_app_key="x",
        min_postings=5, max_broaden_retries=2, max_clarify_rounds=2,
        cache_dir=Path(tempfile.mkdtemp(prefix="scout-test-cache-")),
    )
    base.update(overrides)
    return Settings(**base)


def _text(messages) -> str:
    return "\n".join(str(m.content) for m in messages)


class _Runner:
    def __init__(self, fn: Callable):
        self.fn = fn

    def invoke(self, messages):
        return self.fn(messages)


class FakeLLM:
    """Mimics .with_structured_output(Model) and .bind_tools([...]) of a chat model."""

    def __init__(self, clarity: Callable[[str], ClarityCheck], plan: SearchPlan | None = None,
                 make_tool_calls: bool = True, relevance: Callable[[str], TitleVerdicts] | None = None):
        self.clarity_fn = clarity
        self.relevance_fn = relevance or verdicts_for(lambda title: True)  # default: keep everything
        self.relevance_prompts: list[str] = []
        self.plan = plan or SearchPlan(
            country_code="us", title_variants=["software engineer"], where="Austin",
            max_days_old=30, target_postings=50,
        )
        self.make_tool_calls = make_tool_calls
        self.clarity_prompts: list[str] = []

    def with_structured_output(self, schema):
        if schema is ClarityCheck:
            def run(messages):
                text = _text(messages)
                self.clarity_prompts.append(text)
                return self.clarity_fn(text)
            return _Runner(run)
        if schema is SearchPlan:
            return _Runner(lambda messages: self.plan)
        if schema is TitleVerdicts:
            def run_relevance(messages):
                text = _text(messages)
                self.relevance_prompts.append(text)
                return self.relevance_fn(text)
            return _Runner(run_relevance)
        raise ValueError(f"unexpected schema {schema}")

    def bind_tools(self, tools):
        def run(messages):
            if not self.make_tool_calls:
                return AIMessage(content="")
            calls = [
                {"name": "search_jobs", "args": {"what": v}, "id": f"call{i}", "type": "tool_call"}
                for i, v in enumerate(self.plan.title_variants)
            ]
            return AIMessage(content="", tool_calls=calls)
        return _Runner(run)


_CANDIDATE_LINE = re.compile(r"^(\d+)\. Title: (.*?) \| Snippet:", re.MULTILINE)


def candidates_in(prompt_text: str) -> list[tuple[int, str]]:
    """The numbered (index, title) pairs the relevance prompt asked the model to judge."""
    return [(int(i), title) for i, title in _CANDIDATE_LINE.findall(prompt_text)]


def verdicts_for(is_relevant: Callable[[str], bool], reason: str = "fake reason") -> Callable[[str], TitleVerdicts]:
    """Build a fake relevance responder: one verdict per numbered title in the prompt."""
    def respond(prompt_text: str) -> TitleVerdicts:
        return TitleVerdicts(verdicts=[
            TitleVerdict(index=i, relevant=is_relevant(title), reason=reason)
            for i, title in candidates_in(prompt_text)
        ])
    return respond


def make_posting(i: int, title="Software Engineer", company=None, description="python sql",
                 salary_min=None, salary_max=None, predicted=False, source_country="") -> dict[str, Any]:
    return {
        "id": f"id{i}", "title": title, "company": company or f"Company {i % 4}", "location": f"City {i}",
        "description": description, "salary_min": salary_min, "salary_max": salary_max,
        "salary_is_predicted": predicted,
        "contract_type": "", "contract_time": "", "category": "", "created": "2026-12-01T00:00:00Z",
        "url": "", "source_query": title, "source_country": source_country,
    }


def make_fake_search_tool(handler: Callable[[int, dict], dict]):
    """handler(call_number, args) -> tool output dict. Returns (tool, recorded_calls)."""
    calls: list[dict] = []

    @tool
    def search_jobs(country: str, what: str, where: str = "", max_days_old: int = 30,
                    results_per_page: int = 50, pages: int = 1) -> dict:
        """Fake jobs search."""
        calls.append({"country": country, "what": what, "where": where, "max_days_old": max_days_old})
        out = handler(len(calls), calls[-1])
        # Like the real tool, stamp each posting with the country of the request that returned it.
        # A posting that already carries a country (set by a test) is left alone.
        for posting in out.get("postings", []):
            if not posting.get("source_country"):
                posting["source_country"] = country.strip().lower()
        return out

    return search_jobs, calls


def ok(n: int, start: int = 0) -> dict:
    return {"postings": [make_posting(start + i) for i in range(n)], "total_count": n,
            "pages_fetched": 1, "error": None, "error_type": None}


def ok_titles(titles: list[str], start: int = 0) -> dict:
    """A tool result whose postings have the given titles (ids start+0, start+1, ...)."""
    return {"postings": [make_posting(start + i, title=t) for i, t in enumerate(titles)],
            "total_count": len(titles), "pages_fetched": 1, "error": None, "error_type": None}


def ok_postings(postings: list[dict[str, Any]]) -> dict:
    """A tool result carrying exactly these postings."""
    return {"postings": postings, "total_count": len(postings), "pages_fetched": 1,
            "error": None, "error_type": None}


def empty() -> dict:
    return {"postings": [], "total_count": 0, "pages_fetched": 1, "error": None, "error_type": None}
