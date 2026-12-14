"""Aggregate-only briefs must not leak listing-level data; local briefs must stay out of samples folders."""
import json

import pytest

from scout.brief import build_brief, check_out_dir, redact, render_markdown, brief_json
from tests.brief_fixture import CLOCK, LEAK_TOKENS, run_state, strings_in

NOW = CLOCK()


@pytest.fixture(scope="module")
def state():
    return run_state()


@pytest.fixture(scope="module")
def agg(state):
    return build_brief(state, NOW, aggregate_only=True)


def test_no_leak_token_in_json_or_markdown(agg):
    blob = brief_json(agg) + render_markdown(agg)
    assert [t for t in LEAK_TOKENS if t in blob] == []


def test_local_brief_does_contain_listing_detail(state):
    blob = brief_json(build_brief(state, NOW))
    assert "zzid1" in blob and "example.test" in blob  # proves the leak scan can actually detect leaks


def test_employers_are_anonymised(agg):
    emp = agg.analyses["demand"]["employers"] if "employers" in agg.analyses["demand"] else None
    text = json.dumps(agg.analyses["demand"])
    assert "Employer 1" in text and "employer-1" in text
    assert emp is None or all(e["name"].startswith("Employer ") for e in emp)


def test_projection_fields(agg):
    assert "ids_by_bucket" not in json.dumps(agg.analyses["salary"])
    pred = agg.analyses["salary"].get("predicted") or {}
    assert pred.get("observed_min") is None and pred.get("observed_max") is None
    assert all(s["supporting_ids"] == [] for s in agg.analyses["skills"].get("skills", []) if "supporting_ids" in s)
    assert agg.evidence is None and agg.detail_level == "aggregate_only"
    assert agg.recommendations.suggested_title == "Data Analyst"


def test_aggregate_run_notes_have_no_raw_notes(agg):
    assert agg.run_notes.notes == [] or all("zzid" not in n and "Zork" not in n for n in agg.run_notes.notes)


def test_attribution_in_both_modes(state, agg):
    local = build_brief(state, NOW)
    for b in (agg, local):
        assert "The Adzuna API" in b.attribution and "adzuna.co.uk" in render_markdown(b)
    assert "does not resolve" in agg.detail_note


def test_aggregate_numbers_equal_local_numbers(state, agg):
    local = build_brief(state, NOW)
    assert agg.hiring_outlook == local.hiring_outlook
    assert [(i.id, i.n, i.confidence) for i in agg.insights] == [(i.id, i.n, i.confidence) for i in local.insights]
    assert agg.recommendations.salary_band == local.recommendations.salary_band


def test_failed_aggregate_brief_has_no_raw_error_text():
    st = {"role": "R", "location": "L", "fatal_error": "boom", "fetch_errors": ["x key=AI" + "zaSyABCDEFGHIJKLMNOPQRSTUVWXYZ0123456"]}
    blob = brief_json(build_brief(st, NOW, aggregate_only=True))
    assert "AIza" not in blob


@pytest.mark.parametrize("path", ["samples/x", "a/Samples/b", "samples"])
def test_full_detail_refused_in_samples(path):
    with pytest.raises(ValueError):
        check_out_dir(path, aggregate_only=False)
    assert check_out_dir(path, aggregate_only=True)


def test_full_detail_allowed_elsewhere():
    assert str(check_out_dir("output/run1", False)).replace("\\", "/") == "output/run1"


@pytest.mark.parametrize("secret", [
    "AI" + "zaSyA1234567890abcdefghijklmnopqrstuv", "app_key=abc123secret", "key=abc123secret", "Bearer abcdef123456"])
def test_redact_removes_credentials(secret):
    out = redact(f"request failed: {secret} end")
    assert "abc123" not in out and "AIzaSy" not in out and "abcdef123456" not in out


def test_strings_helper_covers_nested():
    assert "a" in set(strings_in({"k": [{"a": 1}]}))
