"""Brief assembly: required sections, insights, recommendations, outlook rubric, failures and bad data."""
import copy
import json
import re

import pytest

from scout import brief as B
from scout.brief import build_brief, render_markdown
from scout.brief_schemas import MarketBrief
from scout.salary import markdown_section as salary_markdown
from tests.brief_fixture import CLOCK, fixture_postings, make_graph, run_state

NOW = CLOCK()


@pytest.fixture(scope="module")
def state():
    return run_state()


@pytest.fixture(scope="module")
def brief(state):
    return build_brief(state, NOW)


# ----------------------------------------------------------------------------- required sections (PDF step 5)
def test_all_required_sections_exist(brief):
    assert brief.status == "ok" and brief.schema_version == "1"
    assert brief.summary and brief.insights and brief.recommendations and brief.hiring_outlook and brief.run_notes
    assert 2 <= len(re.findall(r"\.(?:\s|$)", brief.summary)) <= 3  # "2-3 sentences"


def test_every_insight_has_a_posting_count_and_a_confidence_tag_when_one_exists(brief):
    ids = {i.id for i in brief.insights}
    assert {"volume", "recency", "employers", "salary", "skills", "contract"} <= ids
    for insight in brief.insights:
        assert isinstance(insight.n, int) and insight.n >= 0
        assert insight.confidence in ("Low", "Medium", "High")
        assert insight.confidence_key


def test_recommendations_carry_title_salary_band_and_skills(brief, state):
    rec = brief.recommendations
    assert rec.suggested_title == "Data Analyst" and [(c.title, c.count) for c in rec.title_candidates][0] == ("Data Analyst", 43)
    stats = state["salary_analysis"]["stats"]
    assert (rec.salary_band.low, rec.salary_band.median, rec.salary_band.high) == (stats["p25"], stats["median"], stats["p75"])
    assert rec.salary_band.currency == "INR" and rec.salary_band.n == stats["n"]
    names = [s.name for s in rec.top_skills]
    assert names[0] == "Python" and len(rec.top_skills) <= 7 and all(s.pct > 0 for s in rec.top_skills)


def test_exactly_one_outlook_with_a_one_line_reason(brief):
    o = brief.hiring_outlook
    assert o.label in ("Favourable", "Competitive", "Hard to fill") and "\n" not in o.reason
    assert "talent supply was not measured" in o.reason and "NOT a measurement of talent supply" in o.basis
    assert len(o.signals) == 3


def test_run_notes_hold_questions_answers_counts_and_assumptions(brief):
    rn = brief.run_notes
    assert rn.questions_asked == [] and rn.assumptions == ["Treated Bangalore as the city of Bengaluru."]
    assert (rn.search.fetched, rn.search.relevant, rn.search.country) == (63, 63, "in")
    assert any("Relevance check" in n for n in rn.notes)


# ----------------------------------------------------------------------------- numbers in prose come from the analyses
def _numbers(obj, out):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, out)


def test_every_number_in_an_insight_exists_in_the_analyses(brief):
    allowed = {3.0, 5.0}  # the words "top 3"
    _numbers(brief.analyses, allowed)
    allowed.add(float(len(brief.evidence)))
    for insight in brief.insights:
        for token in re.findall(r"\d[\d,]*\.?\d*", insight.text):
            assert float(token.replace(",", "").rstrip(".")) in allowed, (insight.id, token)


def test_salary_is_embedded_verbatim_and_rendered_by_the_existing_renderer(brief, state):
    assert brief.analyses["salary"] == state["salary_analysis"]
    md = render_markdown(brief)
    assert "\n".join(salary_markdown(state["salary_analysis"])) in md
    start = state["report_markdown"].index("## Salary analysis")
    section = state["report_markdown"][start:].split("\n## ")[0].strip()
    assert section in md  # identical to the section the Day 4 report prints


def test_withheld_salary_is_stated_and_has_no_median_figure():
    rows = [r for r in fixture_postings() if r["salary_min"] is None]  # no usable salary at all
    st = run_state(rows=rows)
    b = build_brief(st, NOW)
    salary = next(i for i in b.insights if i.id == "salary")
    assert "withheld" in salary.text and "median" not in salary.text and salary.confidence is None
    assert b.recommendations.salary_band.low is None and b.recommendations.salary_band.note
    assert "not enough advertised salary data" in b.summary


# ----------------------------------------------------------------------------- hiring outlook rubric
def demand(parsed=20, in14=10, distinct=15, top3=50.0, windows=True):
    return {"parsed_dates": parsed, "windows": [{"days": 14, "count": in14, "lower_bound": False}] if windows else [],
            "distinct_employers": distinct, "top3_share_pct": top3}


def tags(level="High"):
    return {k: {"level": level, "n": 50, "reasons": []} for k in ("volume", "recency", "employers")}


@pytest.mark.parametrize("relevant,kw,label,high", [
    (100, dict(), "Hard to fill", 3),                 # every threshold exactly met
    (99, dict(), "Competitive", 2),                   # volume one short
    (100, dict(in14=9), "Competitive", 2),            # 45% fresh
    (100, dict(in14=10), "Hard to fill", 3),          # exactly 50%
    (100, dict(distinct=14), "Competitive", 2),
    (100, dict(top3=50.1), "Competitive", 2),
    (50, dict(distinct=3, top3=90.0, in14=0), "Favourable", 0),
    (50, dict(windows=False), "Competitive", 1),      # only breadth is high; freshness unavailable
])
def test_outlook_boundaries(relevant, kw, label, high):
    o = B._outlook({"demand": demand(**kw)}, relevant, tags())
    assert (o.label, o.high_signals) == (label, high)


def test_outlook_confidence_is_capped_and_low_for_thin_samples():
    assert B._outlook({"demand": demand()}, 150, tags("High")).confidence == "Medium"  # never above Medium
    assert B._outlook({"demand": demand()}, 150, tags("Low")).confidence == "Low"
    assert B._outlook({"demand": demand()}, 9, tags("High")).confidence == "Low"       # thin sample
    assert B._outlook({"demand": demand()}, 150, {}).confidence == "Low"               # no tags at all
    mixed = {**tags("High"), "recency": {"level": "Medium", "n": 5, "reasons": []}}
    assert B._outlook({"demand": demand()}, 150, mixed).confidence == "Medium"


def test_unavailable_freshness_is_explained():
    o = B._outlook({"demand": demand(windows=False)}, 150, tags())
    fresh = next(s for s in o.signals if s.name == "freshness")
    assert fresh.high is False and fresh.value is None and "not available" in fresh.detail


# ----------------------------------------------------------------------------- failure, bad data, purity
def test_failed_state_gives_an_honest_failed_brief():
    st = {"role": "Data Analyst", "location": "Bangalore", "fatal_error": "Adzuna rejected the API credentials.",
          "fetch_errors": ["search 'x': app_key=SECRET1 rejected"], "run_notes": ["Request: x"]}
    b = build_brief(st, NOW)
    assert b.status == "failed" and "credentials" in b.summary and b.failure_reason
    assert b.insights == [] and b.recommendations is None and b.hiring_outlook is None
    assert b.data_quality.partial_fetch_failure and "SECRET1" not in json.dumps(b.model_dump())
    md = render_markdown(b)
    assert md.startswith("# Talent market brief could not be produced") and "## Reason" in md


def test_empty_state_does_not_crash():
    b = build_brief({}, NOW)
    assert b.status == "failed" and render_markdown(b)


def test_malformed_and_incomplete_postings_are_handled(state):
    st = copy.deepcopy(state)
    st["relevant_postings"] = st["relevant_postings"][:3] + [
        {"id": None, "title": None, "company": None, "url": "javascript:alert(1)"},
        {"id": "dup", "title": "Café Analyst ü", "url": "ftp://x"}, {"id": "dup", "title": "Café Analyst ü"}, {},
    ]
    b = build_brief(st, NOW)
    urls = [e.url for e in b.evidence]
    assert all(u == "" or u.startswith("http") for u in urls)
    assert sum(1 for e in b.evidence if e.id == "dup") == 2  # duplicates are kept, not merged
    assert any(e.title == "Café Analyst ü" for e in b.evidence)
    MarketBrief.model_validate(b.model_dump(mode="json"))


def test_more_than_200_postings(state):
    big = run_state(rows=fixture_postings(450), thread="big")
    b = build_brief(big, NOW)
    assert len(b.evidence) == 453 and b.run_notes.search.relevant == 453
    assert b.hiring_outlook.signals[0].high  # 453 relevant postings: the volume signal fires


def test_state_is_not_modified_and_the_result_validates(state, brief):
    before = copy.deepcopy(state)
    again = build_brief(state, NOW)
    assert state == before and again == brief
    assert MarketBrief.model_validate(json.loads(json.dumps(brief.model_dump(mode="json")))) == brief
    with pytest.raises(ValueError):
        json.dumps({"x": float("nan")}, allow_nan=False)


def test_limitations_and_attribution(brief):
    text = " ".join(brief.limitations)
    assert "no trend" in text and "demand-side proxy" in text and "snippets" in text
    assert "no predicted flag" in text  # the known salary_is_predicted issue is disclosed, not fixed here
    assert "The Adzuna API" in brief.attribution and "adzuna.co.uk" in brief.attribution


def test_markdown_is_ascii_for_ascii_data_and_has_every_required_heading(brief):
    md = render_markdown(brief)
    assert md.isascii()
    for heading in ("## Summary", "## Insights", "## Recommendations", "## Hiring outlook", "## Run notes",
                    "## Data quality", "## Limitations", "## Attribution and detail level"):
        assert heading in md


def test_insight_wording_starts_with_a_capital():
    st = run_state()
    for i in build_brief(st, NOW).insights:
        assert i.text[0].isupper() or i.text[0].isdigit(), i.text
