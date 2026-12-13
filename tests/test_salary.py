"""Tests for the deterministic salary analysis (scout/salary.py) and the analyse_salary node."""
import copy
import json

import pytest

from scout.adzuna_client import ADZUNA_COUNTRIES
from scout.nodes import ScoutNodes
from scout.salary import (
    BUCKETS, CURRENCY_BY_COUNTRY, INSPECTED_COUNTRIES, MIN_ELIGIBLE, UNITS_ASSUMPTION,
    analyse_salary, markdown_section, summary_line,
)
from scout.schemas import PredictedSalarySummary, SalaryAnalysis
from tests.fakes import make_settings


def P(i, lo, hi, predicted=False, country="in", **extra):
    """A normalised posting dict with just the fields the salary analysis reads."""
    posting = {"id": f"p{i}", "salary_min": lo, "salary_max": hi, "salary_is_predicted": predicted,
               "source_country": country}
    posting.update(extra)
    return posting


def eligible_five(country="in"):
    # midpoints: 150, 250, 400, 500, 800
    ranges = [(100, 200), (200, 300), (300, 500), (400, 600), (500, 1100)]
    return [P(i, lo, hi, country=country) for i, (lo, hi) in enumerate(ranges)]


def bucket_of(posting, country="in"):
    result = analyse_salary([posting], country)
    found = [b for b, ids in result.ids_by_bucket.items() if ids]
    assert len(found) == 1, found  # exactly one bucket per posting
    return found[0]


# ----------------------------------------------------------------------------- statistics
def test_statistics_match_a_hand_computed_sample():
    a = analyse_salary(eligible_five(), "in")
    assert a.status == "available" and a.counts.eligible == 5
    assert a.stats.n == 5
    assert a.stats.median == 400  # midpoints 150, 250, 400, 500, 800
    assert (a.stats.p25, a.stats.p75) == (250, 500)  # inclusive quartiles land on 2nd and 4th value
    assert (a.stats.observed_min, a.stats.observed_max) == (100, 1100)  # raw lowest min / highest max
    assert "inclusive" in a.stats.method and "Midpoint" in a.stats.method


def test_percentiles_interpolate_for_an_even_sample():
    postings = [P(i, v, v) for i, v in enumerate([10, 20, 30, 40, 50, 60])]  # min == max is a valid point salary
    a = analyse_salary(postings, "in")
    assert a.stats.median == 35 and a.stats.p25 == 22.5 and a.stats.p75 == 47.5


def test_midpoint_is_used_not_min_or_max():
    # ranges (100,300) (200,500) (300,700) (400,900) (500,1100): midpoints 200, 350, 500, 650, 800
    ranges = [(100, 300), (200, 500), (300, 700), (400, 900), (500, 1100)]
    a = analyse_salary([P(i, lo, hi) for i, (lo, hi) in enumerate(ranges)], "in")
    assert a.stats.median == 500 and (a.stats.p25, a.stats.p75) == (350, 650)
    assert a.stats.median != 300 and a.stats.median != 700  # the medians of the minimums / of the maximums


def test_order_of_postings_does_not_change_the_result():
    forward = analyse_salary(eligible_five(), "in")
    backward = analyse_salary(list(reversed(eligible_five())), "in")
    assert forward.stats == backward.stats


def test_analysis_is_deterministic():
    postings = eligible_five() + [P(9, 5, 3), P(10, 1, 2, predicted=True)]
    assert analyse_salary(postings, "in").model_dump() == analyse_salary(postings, "in").model_dump()


# ----------------------------------------------------------------------------- minimum sample
def test_four_eligible_records_show_no_statistics():
    a = analyse_salary(eligible_five()[:4], "in")
    assert a.status == "insufficient_sample" and a.stats is None
    assert "at least 5" in a.reason and "4" in a.reason
    assert a.counts.eligible == 4  # still counted and reported


def test_exactly_five_eligible_records_show_statistics():
    assert analyse_salary(eligible_five(), "in").status == "available"
    assert MIN_ELIGIBLE == 5


def test_no_eligible_records_is_no_salary_data():
    a = analyse_salary([P(1, None, None), P(2, 10, 20, predicted=True)], "in")
    assert a.status == "no_salary_data" and a.stats is None and a.coverage_pct == 0.0


def test_empty_input_is_handled():
    a = analyse_salary([], "in")
    assert a.status == "no_salary_data" and a.coverage_pct is None and a.counts.relevant_postings == 0
    assert "no relevant postings" in a.reason.lower()


def test_minimum_can_be_changed_but_not_below_two():
    assert analyse_salary(eligible_five()[:3], "in", min_records=3).status == "available"
    with pytest.raises(ValueError):
        analyse_salary(eligible_five(), "in", min_records=1)


def test_predicted_postings_do_not_help_reach_the_minimum():
    postings = eligible_five()[:4] + [P(i + 50, 100, 200, predicted=True) for i in range(10)]
    a = analyse_salary(postings, "in")
    assert a.status == "insufficient_sample" and a.counts.eligible == 4 and a.counts.predicted == 10


# ----------------------------------------------------------------------------- predicted vs non-predicted
def test_predicted_values_never_change_the_statistics():
    base = analyse_salary(eligible_five(), "in")
    huge = [P(100 + i, 5_000_000, 9_000_000, predicted=True) for i in range(30)]
    mixed = analyse_salary(eligible_five() + huge, "in")
    assert mixed.stats == base.stats
    assert mixed.counts.eligible == 5 and mixed.counts.predicted == 30
    assert mixed.coverage_pct == round(5 * 100 / 35, 1)


def test_predicted_block_reports_count_and_observed_range_only():
    postings = eligible_five() + [P(20, 1000, 2000, predicted=True), P(21, 500, 3000, predicted=True),
                                  P(22, 9, 3, predicted=True), P(23, None, 7, predicted=True)]
    a = analyse_salary(postings, "in")
    p = a.predicted
    assert p.count == 4 and p.valid_range_count == 2  # reversed and incomplete predicted ranges do not count as valid
    assert (p.observed_min, p.observed_max) == (500, 3000)
    assert "not advertised pay" in p.label and "excluded from the statistics" in p.label
    assert not ({"median", "p25", "p75"} & set(PredictedSalarySummary.model_fields))  # no statistics for predicted


def test_predicted_range_is_empty_when_no_predicted_range_is_valid():
    a = analyse_salary(eligible_five() + [P(30, 9, 3, predicted=True)], "in")
    assert a.predicted.count == 1 and a.predicted.valid_range_count == 0
    assert a.predicted.observed_min is None and a.predicted.observed_max is None


def test_predicted_flag_without_any_salary_values_is_no_salary():
    assert bucket_of(P(1, None, None, predicted=True)) == "no_salary"


@pytest.mark.parametrize("flag", [False, 0, "0", "false", " False "])
def test_flag_values_meaning_not_predicted(flag):
    assert bucket_of(P(1, 100, 200, predicted=flag)) == "eligible"


@pytest.mark.parametrize("flag", [True, 1, "1", "true", "TRUE", "yes"])
def test_flag_values_meaning_predicted(flag):
    assert bucket_of(P(1, 100, 200, predicted=flag)) == "predicted"


@pytest.mark.parametrize("flag", [None, "", "maybe", 2, 0.5, [], {}])
def test_unreadable_flag_is_never_assumed_to_be_non_predicted(flag):
    assert bucket_of(P(1, 100, 200, predicted=flag)) == "unknown_predicted_flag"


def test_missing_flag_key_is_excluded_and_counted():
    posting = {"id": "x", "salary_min": 100, "salary_max": 200, "source_country": "in"}
    a = analyse_salary([posting] + eligible_five(), "in")
    assert a.counts.unknown_predicted_flag == 1 and a.counts.eligible == 5
    assert any("no readable predicted flag" in n for n in a.notes)


# ----------------------------------------------------------------------------- invalid and incomplete ranges
@pytest.mark.parametrize("lo, hi, expected", [
    (None, None, "no_salary"),
    ("", "   ", "no_salary"),
    (100, None, "incomplete"),
    (None, 100, "incomplete"),
    (100, "", "incomplete"),
    (0, 100, "invalid"),
    (100, 0, "invalid"),
    (-5, 100, "invalid"),
    (100, -1, "invalid"),
    (float("nan"), 100, "invalid"),
    (100, float("inf"), "invalid"),
    (float("-inf"), 100, "invalid"),
    ("abc", 100, "invalid"),
    ("50000", "60000", "invalid"),  # strings are not parsed: the pipeline gives numbers or None
    (True, 100, "invalid"),
    (10**400, 5, "invalid"),  # too large for a float
    ([1], {"a": 1}, "invalid"),
    (200, 100, "reversed"),
    (100, 100, "eligible"),
    (100, 200, "eligible"),
    (1, 2, "eligible"),
])
def test_non_predicted_range_classification(lo, hi, expected):
    assert bucket_of(P(1, lo, hi)) == expected


def test_unusable_non_predicted_ranges_are_counted_but_never_used():
    postings = eligible_five() + [P(60, None, None), P(61, 100, None), P(62, -1, 5), P(63, 9, 3)]
    a = analyse_salary(postings, "in")
    c = a.counts
    assert (c.no_salary, c.incomplete, c.invalid, c.reversed) == (1, 1, 1, 1)
    assert a.stats == analyse_salary(eligible_five(), "in").stats
    assert a.ids_by_bucket["reversed"] == ["p63"] and a.ids_by_bucket["invalid"] == ["p62"]


def test_missing_salary_keys_entirely_are_no_salary():
    assert bucket_of({"id": "k", "source_country": "in", "salary_is_predicted": False}) == "no_salary"


def test_every_relevant_posting_is_in_exactly_one_bucket():
    postings = (eligible_five() + [P(70, None, None), P(71, 1, None), P(72, 0, 1), P(73, 5, 3),
                                   P(74, 1, 9, predicted=True), P(75, 1, 9, predicted=None),
                                   P(76, 1, 9, country="us"), P(77, 1, 9, country="")])
    a = analyse_salary(postings, "in")
    c = a.counts
    assert c.relevant_postings == len(postings)
    assert sum(getattr(c, b) for b in BUCKETS) == len(postings)
    all_ids = [i for ids in a.ids_by_bucket.values() for i in ids]
    assert sorted(all_ids) == sorted(p["id"] for p in postings)
    assert set(a.ids_by_bucket) == set(BUCKETS)  # every bucket key is present, even when empty


def test_coverage_percentage():
    postings = eligible_five() + [P(80 + i, None, None) for i in range(7)]  # 5 of 12
    assert analyse_salary(postings, "in").coverage_pct == 41.7
    assert analyse_salary(eligible_five(), "in").coverage_pct == 100.0


# ----------------------------------------------------------------------------- country isolation
def test_postings_from_other_countries_are_never_pooled():
    inr = eligible_five("in")
    usd = [P(100 + i, 100_000 * (i + 1), 100_000 * (i + 1) + 50_000, country="us") for i in range(8)]
    only_in = analyse_salary(inr, "in")
    mixed = analyse_salary(inr + usd, "in")
    assert mixed.stats == only_in.stats  # USD values did not move any statistic
    assert mixed.counts.other_country == 8 and mixed.counts.other_country_breakdown == {"us": 8}
    assert mixed.counts.eligible == 5 and mixed.currency == "INR"
    assert any("other countries were not analysed or pooled" in n for n in mixed.notes)
    us = analyse_salary(inr + usd, "us")  # same list, other country: only the USD postings count
    assert us.currency == "USD" and us.counts.eligible == 8 and us.counts.other_country == 5
    assert us.stats.median != only_in.stats.median


def test_country_is_taken_from_source_country_not_from_location_text():
    posting = P(1, 100, 200, country="us", location="Bangalore, Karnataka, India")
    assert bucket_of(posting, "in") == "other_country"
    assert bucket_of(posting, "us") == "eligible"


def test_missing_source_country_is_excluded_not_assumed():
    nocountry = {"id": "n", "salary_min": 100, "salary_max": 200, "salary_is_predicted": False}
    a = analyse_salary(eligible_five() + [nocountry, P(90, 1, 2, country="")], "in")
    assert a.counts.country_unknown == 2 and a.counts.eligible == 5
    assert any("no recorded request country" in n for n in a.notes)


def test_country_codes_are_compared_case_insensitively():
    a = analyse_salary([P(i, 100, 200, country="IN ") for i in range(5)], " In")
    assert a.country == "in" and a.counts.eligible == 5 and a.currency == "INR"


def test_other_country_breakdown_is_per_country():
    postings = eligible_five() + [P(200, 1, 2, country="us"), P(201, 1, 2, country="us"), P(202, 1, 2, country="gb")]
    assert analyse_salary(postings, "in").counts.other_country_breakdown == {"gb": 1, "us": 2}


# ----------------------------------------------------------------------------- currency
def test_unknown_country_returns_currency_unknown_and_no_figures():
    postings = eligible_five("xx") + [P(300, 1000, 2000, predicted=True, country="xx")]
    a = analyse_salary(postings, "xx")
    assert a.status == "currency_unknown" and a.currency is None and a.stats is None
    assert a.predicted.observed_min is None and a.predicted.observed_max is None  # no unlabelled range
    assert a.counts.eligible == 5 and a.counts.predicted == 1  # counts are still reported
    assert "'xx'" in a.reason and "withheld" in a.reason


def test_empty_country_returns_currency_unknown():
    a = analyse_salary(eligible_five(), "")
    assert a.status == "currency_unknown" and "No country was recorded" in a.reason and a.stats is None


def test_country_not_in_the_table_is_unknown_even_if_postings_match():
    assert "ru" not in CURRENCY_BY_COUNTRY
    assert analyse_salary(eligible_five("ru"), "ru").status == "currency_unknown"


def test_currency_table_covers_exactly_the_supported_countries():
    assert set(CURRENCY_BY_COUNTRY) == set(ADZUNA_COUNTRIES)
    assert all(len(code) == 3 and code.isupper() for code in CURRENCY_BY_COUNTRY.values())


def test_currency_table_matches_unicode_cldr_via_babel():
    numbers = pytest.importorskip("babel.numbers", reason="install babel to cross-check the currency table with CLDR")
    for country, currency in CURRENCY_BY_COUNTRY.items():
        assert numbers.get_territory_currencies(country.upper()) == [currency], country


@pytest.mark.parametrize("country, currency", [("in", "INR"), ("us", "USD"), ("gb", "GBP"), ("au", "AUD"), ("ch", "CHF")])
def test_currency_is_attached_per_country(country, currency):
    a = analyse_salary(eligible_five(country), country)
    assert a.currency == currency and "CLDR" in a.currency_source


# ----------------------------------------------------------------------------- units assumption
def test_units_assumption_is_documented_as_an_assumption():
    a = analyse_salary(eligible_five(), "in")
    assert a.period == "annual" and a.units_assumption == UNITS_ASSUMPTION
    for phrase in ("ANNUAL", "not verified for every posting", "5 manually inspected", "No conversion is applied"):
        assert phrase in UNITS_ASSUMPTION


def test_units_inspected_flag_and_caution_note():
    assert INSPECTED_COUNTRIES == {"in", "us"}
    inspected = analyse_salary(eligible_five("in"), "in")
    assert inspected.units_inspected and not any("not manually inspected" in n for n in inspected.notes)
    other = analyse_salary(eligible_five("gb"), "gb")
    assert not other.units_inspected and any("not manually inspected" in n for n in other.notes)


def test_values_are_not_converted_or_rescaled():
    a = analyse_salary([P(i, 10_000, 20_000) for i in range(5)], "in")  # looks "monthly" but is never rescaled
    assert a.stats.median == 15_000 and a.stats.observed_min == 10_000


def test_predicted_outnumbering_non_predicted_is_flagged():
    postings = eligible_five() + [P(400 + i, 1, 2, predicted=True) for i in range(6)]
    assert any("outnumber" in n for n in analyse_salary(postings, "in").notes)
    assert not any("outnumber" in n for n in analyse_salary(eligible_five(), "in").notes)


# ----------------------------------------------------------------------------- original data
def test_input_postings_are_never_modified():
    postings = eligible_five() + [P(500, None, 9), P(501, "x", 3, predicted=True), P(502, 4, 3, country="us")]
    before = copy.deepcopy(postings)
    analyse_salary(postings, "in")
    assert postings == before


def test_raw_values_are_preserved_in_the_observed_range():
    a = analyse_salary([P(i, 1234.5 + i, 9999.75) for i in range(5)], "in")
    assert a.stats.observed_min == 1234.5 and a.stats.observed_max == 9999.75


def test_result_is_json_serialisable_and_round_trips():
    a = analyse_salary(eligible_five() + [P(9, 1, 2, predicted=True)], "in")
    data = json.loads(json.dumps(a.model_dump()))
    assert SalaryAnalysis.model_validate(data) == a


# ----------------------------------------------------------------------------- presentation
def test_markdown_keeps_predicted_separate_and_never_says_employer_disclosed():
    postings = eligible_five() + [P(600, 1000, 2000, predicted=True)]
    text = "\n".join(markdown_section(analyse_salary(postings, "in")))
    assert "## Salary analysis" in text and "median INR 400" in text and "INR 250 to 500" in text
    assert "NOT in the figures above" in text and "estimates, not advertised pay" in text
    assert "ANNUAL" in text and "not verified for every posting" in text
    assert "employer" not in text.lower()


def test_markdown_shows_no_numbers_when_statistics_are_withheld():
    figures = ("Midpoint salary", "Currency and period", "Raw advertised ranges", "Method:", "median")
    text = "\n".join(markdown_section(analyse_salary(eligible_five()[:3], "in")))
    assert "insufficient_sample" in text and not any(f in text for f in figures)
    text = "\n".join(markdown_section(analyse_salary(eligible_five("xx") + [P(9, 1, 2, True, "xx")], "xx")))
    assert "currency_unknown" in text and not any(f in text for f in figures)
    assert "Adzuna-predicted salaries" in text and "observed range" not in text  # count only, no unlabelled range


def test_summary_line_mentions_status_and_counts():
    line = summary_line(analyse_salary(eligible_five() + [P(9, 1, 2, predicted=True)], "in"))
    assert "IN" in line and "INR" in line and "status=available" in line
    assert "5 of 6 relevant postings eligible" in line and "1 predicted" in line


# ----------------------------------------------------------------------------- the graph node, called directly
def test_node_needs_no_llm_and_reads_the_plan_country():
    nodes = ScoutNodes(llm=None, search_tool=None, settings=make_settings())  # no LLM at all: cannot call one
    state = {"search_plan": {"country_code": "in"}, "relevant_postings": eligible_five()}
    update = nodes.analyse_salary(state)
    assert update["salary_analysis"]["status"] == "available"
    assert update["salary_analysis"]["stats"]["median"] == 400
    assert update["run_notes"][0].startswith("Salary analysis (IN, INR")
    assert state["relevant_postings"] == eligible_five()  # untouched


def test_node_reports_currency_unknown_when_the_plan_has_no_country():
    nodes = ScoutNodes(llm=None, search_tool=None, settings=make_settings())
    update = nodes.analyse_salary({"relevant_postings": eligible_five()})
    assert update["salary_analysis"]["status"] == "currency_unknown"
