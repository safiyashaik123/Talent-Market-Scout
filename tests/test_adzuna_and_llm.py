"""Tests for the HTTP client (retries, cache, errors, normalisation), dedupe and the LLM wrapper."""
import pytest
import requests

from scout import llm as llm_module
from scout.adzuna_client import AdzunaAuthError, AdzunaClient, AdzunaError, normalize_job
from scout.dedupe import dedupe_postings
from scout.errors import LLMOutputError, LLMQuotaError
from scout.tools import make_search_tool
from tests.fakes import make_posting


class FakeResponse:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = "body"

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


RAW = {
    "id": "42", "title": "Data Analyst", "company": {"display_name": "Acme"},
    "location": {"display_name": "Bangalore, Karnataka"}, "description": "SQL and Python",
    "salary_min": 800000, "salary_max": 1200000, "salary_is_predicted": "1",
    "created": "2026-12-01T10:00:00Z", "redirect_url": "http://x", "category": {"label": "IT Jobs"},
}


def client(tmp_path, responses, **kw):
    session = FakeSession(responses)
    return AdzunaClient("id", "key", cache_dir=tmp_path, session=session, sleep=lambda s: None, **kw), session


def test_retries_429_then_succeeds(tmp_path):
    c, s = client(tmp_path, [FakeResponse(429), FakeResponse(200, {"count": 1, "results": [RAW]})])
    assert c.search("in", "data analyst")["count"] == 1
    assert s.calls == 2


def test_timeouts_exhaust_retries_with_clear_error(tmp_path):
    c, s = client(tmp_path, [requests.Timeout("secret-url?app_key=abc")] * 4)
    with pytest.raises(AdzunaError) as exc:
        c.search("in", "data analyst")
    assert s.calls == 4  # 1 try + 3 retries
    assert "abc" not in str(exc.value)  # never leak the key


def test_auth_error_is_not_retried(tmp_path):
    c, s = client(tmp_path, [FakeResponse(401)])
    with pytest.raises(AdzunaAuthError):
        c.search("in", "data analyst")
    assert s.calls == 1


def test_second_identical_search_is_served_from_cache(tmp_path):
    c, s = client(tmp_path, [FakeResponse(200, {"count": 1, "results": [RAW]})])
    c.search("in", "data analyst")
    c.search("in", "data analyst")
    assert s.calls == 1


def test_unsupported_country_rejected_before_http(tmp_path):
    c, s = client(tmp_path, [])
    with pytest.raises(AdzunaError):
        c.search("ae", "data analyst")
    assert s.calls == 0


def test_normalize_marks_predicted_salary_and_keeps_missing_as_none():
    p = normalize_job(RAW, source_query="data analyst")
    assert p["salary_is_predicted"] is True  # Adzuna's estimate, not employer-disclosed pay
    assert p["company"] == "Acme" and p["location"] == "Bangalore, Karnataka"
    bare = normalize_job({"id": 1, "title": "X"})
    assert bare["salary_min"] is None and bare["company"] == ""


def test_tool_returns_error_dict_instead_of_raising(tmp_path):
    c, _ = client(tmp_path, [FakeResponse(401)])
    out = make_search_tool(c).invoke({"country": "in", "what": "data analyst"})
    assert out["postings"] == [] and out["error_type"] == "auth"


def test_tool_stops_paging_when_a_page_is_short(tmp_path):
    c, s = client(tmp_path, [FakeResponse(200, {"count": 1, "results": [RAW]})])
    out = make_search_tool(c).invoke({"country": "in", "what": "data analyst", "pages": 3})
    assert len(out["postings"]) == 1 and s.calls == 1


def test_dedupe_by_id_and_by_title_company_location():
    a = make_posting(1)
    same_id = dict(make_posting(2), id=a["id"])
    same_job = dict(make_posting(3), title=a["title"], company=a["company"], location=a["location"])
    other = make_posting(4)
    assert len(dedupe_postings([a, same_id, same_job, other])) == 2


class _Flaky:
    def __init__(self, failures, error):
        self.failures, self.error, self.calls = failures, error, 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error
        return "ok"


def test_invoke_structured_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)
    f = _Flaky(2, ValueError("bad json"))
    assert llm_module.invoke_structured(f, []) == "ok" and f.calls == 3


def test_invoke_structured_quota_error_is_explained(monkeypatch):
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)
    with pytest.raises(LLMQuotaError):
        llm_module.invoke_structured(_Flaky(99, RuntimeError("429 RESOURCE_EXHAUSTED")), [])


def test_invoke_structured_gives_up_on_malformed_output(monkeypatch):
    monkeypatch.setattr(llm_module, "_sleep", lambda s: None)
    with pytest.raises(LLMOutputError):
        llm_module.invoke_structured(_Flaky(99, ValueError("bad json")), [])


# ------------------------------------------------------------------ pacing and rate-limit backoff
def test_quota_errors_back_off_exponentially_before_succeeding(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_module, "_sleep", sleeps.append)
    monkeypatch.delenv("LLM_MIN_INTERVAL_SECONDS", raising=False)
    f = _Flaky(2, RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert llm_module.invoke_structured(f, []) == "ok"
    assert sleeps == [5.0, 10.0]


def test_calls_are_paced_by_the_configured_minimum_interval(monkeypatch):
    sleeps = []
    clock = [100.0]
    monkeypatch.setenv("LLM_MIN_INTERVAL_SECONDS", "5")
    monkeypatch.setattr(llm_module, "_sleep", sleeps.append)
    monkeypatch.setattr(llm_module, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(llm_module, "_last_call_at", 0.0)
    f = _Flaky(0, None)
    llm_module.invoke_structured(f, [])  # long since the last call: no wait
    clock[0] = 101.0
    llm_module.invoke_structured(f, [])  # only 1s later: wait the remaining 4s
    assert sleeps == [4.0]


def test_no_pacing_by_default(monkeypatch):
    sleeps = []
    monkeypatch.delenv("LLM_MIN_INTERVAL_SECONDS", raising=False)
    monkeypatch.setattr(llm_module, "_sleep", sleeps.append)
    llm_module.invoke_structured(_Flaky(0, None), [])
    llm_module.invoke_structured(_Flaky(0, None), [])
    assert sleeps == []


# ------------------------------------------------------------------ source_country comes from the request itself
def test_search_echoes_the_request_country_without_caching_it(tmp_path):
    import json
    c, s = client(tmp_path, [FakeResponse(200, {"count": 1, "results": [RAW]})])
    first = c.search(" IN ", "data analyst")
    assert first["_request_country"] == "in" and first["count"] == 1
    files = list((tmp_path / "adzuna").glob("*.json"))
    assert len(files) == 1 and "_request_country" not in json.loads(files[0].read_text())  # cache format unchanged
    second = c.search("in", "data analyst")  # served from the cache
    assert s.calls == 1 and second["_request_country"] == "in"


def test_tool_stamps_the_request_country_not_the_job_location_text(tmp_path):
    raw = dict(RAW, location={"display_name": "Austin, Texas"})
    c, _ = client(tmp_path, [FakeResponse(200, {"count": 1, "results": [raw]})])
    out = make_search_tool(c).invoke({"country": "IN", "what": "data analyst"})
    assert out["postings"][0]["source_country"] == "in"  # the request said India; the location text says Texas
    assert out["postings"][0]["location"] == "Austin, Texas"


def test_postings_from_different_requests_keep_their_own_country(tmp_path):
    c, _ = client(tmp_path, [FakeResponse(200, {"count": 1, "results": [RAW]}),
                             FakeResponse(200, {"count": 1, "results": [dict(RAW, id="43")]})])
    tool = make_search_tool(c)
    india = tool.invoke({"country": "in", "what": "x"})["postings"][0]
    usa = tool.invoke({"country": "us", "what": "y"})["postings"][0]
    assert (india["source_country"], usa["source_country"]) == ("in", "us")


def test_country_stays_unknown_when_the_client_does_not_report_it():
    class Stub:  # a client that does not echo the request country: the tool must not guess one
        def search(self, *args, **kwargs):
            return {"count": 1, "results": [RAW]}

    out = make_search_tool(Stub()).invoke({"country": "in", "what": "data analyst"})
    assert out["postings"][0]["source_country"] == ""


def test_normalize_job_records_the_country_it_is_given_and_defaults_to_unknown():
    assert normalize_job(RAW, source_country=" GB ")["source_country"] == "gb"
    assert normalize_job(RAW)["source_country"] == ""


def test_salary_fields_are_copied_unchanged_by_normalisation():
    raw = dict(RAW, salary_min=197600, salary_max="210184.0", salary_is_predicted="0")
    p = normalize_job(raw, source_country="us")
    assert (p["salary_min"], p["salary_max"], p["salary_is_predicted"]) == (197600.0, 210184.0, False)
    assert normalize_job(dict(RAW, salary_min=None, salary_max=None))["salary_min"] is None  # missing stays missing
