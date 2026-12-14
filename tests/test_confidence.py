"""Confidence tags: size thresholds, evidence-quality caps, min-of-caps, no tag when unavailable."""
import copy
from datetime import datetime, timezone

import pytest

from scout import confidence as conf
from scout.demand import analyse_demand
from scout.salary import analyse_salary
from scout.skills import analyse_skills
from tests.fakes import make_posting

AS_OF = datetime(2026, 12, 14, tzinfo=timezone.utc)
FILLER = " We are a friendly team with a good workplace and plenty of room to grow here."


def row(i, text="python and sql", salary=True, company=None, contract=""):
    r = make_posting(i, title="Data Analyst", company=company or f"Firm {i}", description=text + FILLER,
                     salary_min=50000 + i if salary else None, salary_max=90000 + i if salary else None,
                     source_country="in")
    r["created"] = "2026-12-10T00:00:00Z"
    r["contract_time"] = contract
    return r


def tags_for(postings, *, min_postings=5, stats=None, fetched=None, total=None):
    demand = analyse_demand(postings, AS_OF, fetched_postings=fetched, total_available=total)
    return conf.assign_confidence(
        relevant=len(postings), min_postings=min_postings, relevance_stats=stats,
        demand=demand.model_dump(), salary=analyse_salary(postings, "in").model_dump(),
        skills=analyse_skills(postings).model_dump(),
    )


# ----------------------------------------------------------------------------- size thresholds
@pytest.mark.parametrize("n,level", [(0, "Low"), (9, "Low"), (10, "Medium"), (29, "Medium"), (30, "High"), (400, "High")])
def test_size_boundaries_on_posting_volume(n, level):
    tags = tags_for([row(i) for i in range(n)], min_postings=5) if n else {}
    if n == 0:
        assert tags == {}
    elif n < 10:
        assert tags["volume"]["level"] == "Low"  # also capped: fewer than 10 relevant postings
    else:
        assert tags["volume"]["level"] == level and tags["volume"]["n"] == n


def test_size_level_function():
    assert [conf.size_level(n) for n in (0, 9, 10, 29, 30)] == [0, 0, 1, 1, 2]


# ----------------------------------------------------------------------------- caps
def test_too_few_relevant_postings_cap_every_tag_at_low():
    tags = tags_for([row(i) for i in range(9)])
    assert {t["level"] for t in tags.values()} == {"Low"}
    assert len(tags["volume"]["reasons"]) == 1  # size already says Low; a limit that changes nothing is not listed
    # The cap itself (defensive: a tag's n can never exceed the relevant count, so size alone already covers it):
    assert conf._global_caps(9, 5, None) == [(0, "limit: only 9 relevant postings (fewer than 10).")]
    assert conf._global_caps(10, 5, None) == [] and conf._global_caps(10, 20, None)[0][0] == 1


def test_below_the_run_minimum_caps_at_medium():
    rows = [row(i) for i in range(35)]
    assert tags_for(rows, min_postings=5)["volume"]["level"] == "High"
    capped = tags_for(rows, min_postings=40)["volume"]
    assert capped["level"] == "Medium" and any("minimum of 40" in r for r in capped["reasons"])


def test_unverified_relevance_share_over_twenty_percent_caps_at_medium():
    rows = [row(i) for i in range(40)]
    assert tags_for(rows, stats={"relevant": 40, "kept_unverified": 8})["volume"]["level"] == "High"   # exactly 20%
    over = tags_for(rows, stats={"relevant": 40, "kept_unverified": 9})["volume"]                      # 22.5%
    assert over["level"] == "Medium" and any("without a successful title check" in r for r in over["reasons"])
    assert tags_for(rows, stats=None)["volume"]["level"] == "High"  # no stats, no cap


def test_truncated_sample_caps_volume_and_recency_but_not_employers():
    rows = [row(i) for i in range(40)]
    full = tags_for(rows, fetched=40, total=40)
    cut = tags_for(rows, fetched=40, total=400)
    assert (full["volume"]["level"], full["recency"]["level"]) == ("High", "High")
    assert (cut["volume"]["level"], cut["recency"]["level"], cut["employers"]["level"]) == ("Medium", "Medium", "High")
    assert any("partial sample" in r for r in cut["volume"]["reasons"])


def test_low_evidence_coverage_caps_the_tag():
    rows = [row(i, contract="full_time" if i < 40 else "") for i in range(200)]   # 20% state a contract field
    tag = tags_for(rows)["contract"]
    assert tag["n"] == 40 and tag["level"] == "Low" and any("under 25%" in r for r in tag["reasons"])
    rows = [row(i, contract="full_time" if i < 80 else "") for i in range(200)]   # 40%: Medium cap
    assert tags_for(rows)["contract"]["level"] == "Medium"
    rows = [row(i, contract="full_time") for i in range(60)]
    assert tags_for(rows)["contract"]["level"] == "High"


def test_contract_with_nothing_stated_is_low_with_n_zero():
    tag = tags_for([row(i) for i in range(40)])["contract"]
    assert (tag["level"], tag["n"]) == ("Low", 0)


def test_salary_is_never_above_medium_because_of_the_units_assumption():
    tag = tags_for([row(i) for i in range(40)])["salary"]
    assert tag["n"] == 40 and tag["level"] == "Medium"
    assert any("annual" in r and r.startswith("limit:") for r in tag["reasons"])


def test_salary_with_thin_coverage_is_low():
    rows = [row(i, salary=i < 6) for i in range(60)]  # 6 usable of 60 = 10%
    assert tags_for(rows)["salary"]["level"] == "Low"


def test_skills_are_never_above_medium_because_they_come_from_snippets():
    tags = tags_for([row(i) for i in range(60)])
    assert tags["skills"]["level"] == "Medium" and any("snippets" in r for r in tags["skills"]["reasons"])
    assert tags["skill:python"]["level"] == "Medium" and tags["skill:python"]["n"] == 60


def test_catalogue_coverage_caps_skills():
    rows = [row(i, "python" if i < 10 else "baking bread and cakes") for i in range(60)]  # 16.7% mention a skill
    tags = tags_for(rows)
    assert tags["skills"]["level"] == "Low" and any("catalogue" in r for r in tags["skills"]["reasons"])
    rows = [row(i, "python" if i < 24 else "baking bread and cakes") for i in range(60)]  # 40%: Medium cap
    assert tags_for(rows)["skills"]["level"] == "Medium"


def test_each_skill_has_its_own_size_level_but_inherits_the_skill_caps():
    rows = [row(i, "python sql tableau" if i < 12 else "python" if i < 52 else "sql" if i < 54 else "other")
            for i in range(60)]
    tags = tags_for(rows)
    assert tags["skill:python"]["level"] == "Medium"    # n=52 would be High, but skills are capped at Medium
    assert tags["skill:tableau"]["level"] == "Medium" and tags["skill:tableau"]["n"] == 12
    assert tags["skill:sql"]["level"] == "Medium" and tags["skill:sql"]["n"] == 14
    few = tags_for([row(i, "python" if i < 5 else "baking bread and cakes and pies") for i in range(40)])
    assert few["skill:python"]["level"] == "Low" and few["skill:python"]["n"] == 5


def test_final_level_is_the_minimum_of_all_limits():
    level = conf._tag(100, [(1, "limit: a"), (0, "limit: b"), (1, "limit: c")], "x")
    assert level.level == "Low" and level.reasons[1:] == ["limit: a", "limit: b", "limit: c"]
    assert conf._tag(100, [], "x").level == "High"
    assert conf._tag(5, [(1, "limit: a")], "x").reasons[1:] == []  # a limit that did not lower the level is not listed


# ----------------------------------------------------------------------------- availability
def test_unavailable_insights_get_no_tag():
    rows = [row(i, salary=i < 2) for i in range(40)]           # only 2 salaries: insufficient sample
    tags = tags_for(rows)
    assert "salary" not in tags and "volume" in tags
    no_text = [make_posting(i, description="", source_country="in") for i in range(20)]
    tags = tags_for(no_text)
    assert "skills" not in tags and not any(k.startswith("skill:") for k in tags)


def test_no_postings_gives_no_tags():
    assert tags_for([]) == {}


def test_missing_inputs_give_no_tags():
    assert conf.assign_confidence(relevant=0, min_postings=5, relevance_stats=None, demand=None, salary=None, skills=None) == {}


# ----------------------------------------------------------------------------- wording and purity
def test_reasons_are_labelled_limits_and_never_use_the_word_median():
    rows = [row(i, contract="full_time" if i < 5 else "") for i in range(40)]
    tags = tags_for(rows, fetched=40, total=400, stats={"relevant": 40, "kept_unverified": 20}, min_postings=60)
    for key, tag in tags.items():
        assert tag["reasons"][0].startswith(("Relevant postings", "Postings", "Postings mentioning")), key
        assert all(r.startswith("limit: ") for r in tag["reasons"][1:]), key
        assert all("median" not in r for r in tag["reasons"]), key


def test_markdown_and_summary():
    tags = tags_for([row(i) for i in range(40)], fetched=40, total=400)
    text = "\n".join(conf.markdown_section(tags))
    assert text.startswith("## Confidence") and "not a statistical probability" in text
    assert "Salary: **Medium**" in text and "individual skill tag(s)" in text
    assert "median" not in text
    assert conf.summary_line(tags).startswith("Confidence tags assigned (")
    assert "no tag" in "\n".join(conf.markdown_section({}))


def test_deterministic_and_inputs_not_mutated():
    rows = [row(i) for i in range(40)]
    demand = analyse_demand(rows, AS_OF).model_dump()
    salary = analyse_salary(rows, "in").model_dump()
    skills = analyse_skills(rows).model_dump()
    before = copy.deepcopy((demand, salary, skills))
    kw = dict(relevant=40, min_postings=5, relevance_stats={"relevant": 40, "kept_unverified": 0},
              demand=demand, salary=salary, skills=skills)
    assert conf.assign_confidence(**kw) == conf.assign_confidence(**kw)
    assert (demand, salary, skills) == before
