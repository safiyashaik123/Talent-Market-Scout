"""Employer, recency and contract analysis: deterministic, traceable, nothing inferred."""
import copy
from datetime import datetime, timezone

import pytest

from scout.demand import analyse_demand, employer_key, markdown_section, parse_created, summary_line
from tests.fakes import make_posting

AS_OF = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)  # a Monday


def p(i, company="Acme", created="2026-12-10T00:00:00Z", **kw):
    row = make_posting(i, company=company, **kw)
    row["created"] = created
    return row


# ----------------------------------------------------------------------------- employers
@pytest.mark.parametrize("name,key", [
    ("Acme Pvt Ltd", "acme"), ("ACME PRIVATE LIMITED", "acme"), ("Acme, Inc.", "acme"), ("The Acme Company", "acme"),
    ("Acme & Sons LLC", "acme and sons"), ("Acme and Sons", "acme and sons"), ("  Acme   ", "acme"),
    ("Tata Consultancy Services Ltd.", "tata consultancy services"), ("GmbH", "gmbh"),
    ("Confidential", ""), ("UNDISCLOSED", ""), ("N/A", ""), ("", ""), (None, ""), (5, ""),
])
def test_employer_key(name, key):
    assert employer_key(name) == key


def test_variants_group_together_and_keep_the_original_spellings():
    rows = [p(1, "Acme Pvt Ltd"), p(2, "Acme Pvt Ltd"), p(3, "ACME Private Limited"), p(4, "Beta Corp")]
    a = analyse_demand(rows, AS_OF)
    top = a.employers[0]
    assert (top.name, top.count, top.key, top.share_pct) == ("Acme Pvt Ltd", 3, "acme", 75.0)
    assert top.variants == {"Acme Pvt Ltd": 2, "ACME Private Limited": 1}  # traceable to the originals
    assert a.employers[1].name == "Beta Corp" and a.distinct_employers == 2


def test_display_name_ties_break_alphabetically():
    a = analyse_demand([p(1, "acme ltd"), p(2, "Acme Ltd")], AS_OF)
    assert a.employers[0].name == "Acme Ltd"


def test_placeholders_are_unlisted_not_an_employer():
    rows = [p(1, "Confidential"), p(2, " "), p(3, "Acme"), p(4, "Acme")]  # make_posting turns "" into a default name
    a = analyse_demand(rows, AS_OF)
    assert (a.employers_named_postings, a.employers_unlisted_postings) == (2, 2)
    assert [e.name for e in a.employers] == ["Acme"] and a.employers[0].share_pct == 100.0


def test_top_ten_and_top3_share():
    rows = [p(i, f"Firm {chr(65 + i % 12)}") for i in range(24)]  # 12 employers, 2 postings each
    a = analyse_demand(rows, AS_OF)
    assert len(a.employers) == 10 and a.distinct_employers == 12 and a.top3_share_pct == 25.0


# ----------------------------------------------------------------------------- dates
@pytest.mark.parametrize("value,expected", [
    ("2026-12-01T10:30:00Z", datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc)),
    ("2026-12-01", datetime(2026, 12, 1, tzinfo=timezone.utc)),
    ("2026-12-01T10:30:00", datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc)),
    ("2026-12-01T10:30:00+05:30", datetime(2026, 12, 1, 5, 0, tzinfo=timezone.utc)),
    ("not a date", None), ("", None), (None, None), (20261201, None),
])
def test_parse_created(value, expected):
    assert parse_created(value) == expected


def test_unparseable_and_future_dates_are_counted_and_excluded():
    rows = [p(1), p(2, created="garbage"), p(3, created=""), p(4, created="2027-01-01T00:00:00Z")]
    a = analyse_demand(rows, AS_OF)
    assert (a.parsed_dates, a.unparseable_dates, a.future_dated) == (1, 2, 1)
    assert a.relevant_postings == 4
    assert any("unreadable posting date" in n for n in a.notes) and any("after the analysis date" in n for n in a.notes)


def test_window_boundaries_use_calendar_days_and_strict_less_than():
    # as_of is 2026-12-14. age 6 -> in 7-day window, age 7 -> not.
    rows = [p(1, created="2026-12-14T23:00:00Z"), p(2, created="2026-12-08"), p(3, created="2026-12-07"),
            p(4, created="2026-11-30"), p(5, created="2026-11-15"), p(6, created="2026-11-14")]
    a = analyse_demand(rows, AS_OF)
    got = {w.days: w.count for w in a.windows}
    assert got == {7: 2, 14: 3, 30: 5}  # ages 0,6,7,14,29,30: age 14 is outside "last 14 days"


def test_windows_longer_than_the_search_range_are_omitted():
    a = analyse_demand([p(1)], AS_OF, max_days_old=14)
    assert [w.days for w in a.windows] == [7, 14]


def test_windows_are_lower_bounds_only_when_the_sample_is_truncated():
    complete = analyse_demand([p(1)], AS_OF, fetched_postings=50, total_available=50)
    assert complete.sample_truncated is False and not any(w.lower_bound for w in complete.windows)
    cut = analyse_demand([p(1)], AS_OF, fetched_postings=50, total_available=400)
    assert cut.sample_truncated is True and all(w.lower_bound for w in cut.windows)
    assert any("lower bounds" in n for n in cut.notes)
    unknown = analyse_demand([p(1)], AS_OF, fetched_postings=50, total_available=None)
    assert unknown.sample_truncated is False


def test_typical_age_newest_oldest_and_weekly_counts():
    rows = [p(1, created="2026-12-14"), p(2, created="2026-12-10"), p(3, created="2026-12-02")]
    a = analyse_demand(rows, AS_OF, max_days_old=30)
    assert (a.newest, a.oldest, a.typical_age_days) == ("2026-12-14", "2026-12-02", 4.0)  # ages 0, 4, 12
    weeks = {w.week_start: w.count for w in a.weekly}
    assert weeks["2026-12-14"] == 1 and weeks["2026-12-07"] == 1 and weeks["2026-11-30"] == 1
    assert list(weeks) == sorted(weeks) and weeks["2026-11-16"] == 0  # zeros are included
    assert len(a.weekly) <= 8


def test_weekly_counts_are_capped_at_eight_weeks():
    assert len(analyse_demand([p(1)], AS_OF, max_days_old=90).weekly) == 8


# ----------------------------------------------------------------------------- contract fields, nothing inferred
def test_contract_fields_are_counted_as_stated_with_a_not_stated_bucket():
    rows = [p(1, ), p(2), p(3), p(4)]
    for row, (ct, ty) in zip(rows, [("full_time", "permanent"), ("full_time", ""), ("", ""), ("", "contract")]):
        row["contract_time"], row["contract_type"] = ct, ty
    a = analyse_demand(rows, AS_OF)
    assert a.contract_time == {"full_time": 2, "not stated": 2}
    assert a.contract_type == {"contract": 1, "permanent": 1, "not stated": 2}
    assert a.contract_stated_postings == 3


def test_nothing_is_inferred_from_the_description():
    row = p(1, description="This is a fully remote contract role, part time, 6 month contract. Work from home.")
    a = analyse_demand([row], AS_OF)
    assert a.contract_time == {"not stated": 1} and a.contract_type == {"not stated": 1}
    assert a.contract_stated_postings == 0
    assert a.working_arrangement == "Not provided by Adzuna's fields; not inferred."
    text = "\n".join(markdown_section(a))
    assert "remote" in text.lower() and "not inferred" in text  # only in the disclaimer
    assert "remote contract" not in text


def test_non_string_contract_values_count_as_not_stated():
    row = p(1)
    row["contract_time"], row["contract_type"] = None, 7
    assert analyse_demand([row], AS_OF).contract_time == {"not stated": 1}


# ----------------------------------------------------------------------------- scope, purity
def test_countries_are_counted_and_mixing_is_noted():
    one = analyse_demand([p(1, source_country="in"), p(2, source_country="in")], AS_OF)
    assert one.countries == {"in": 2} and not any("more than one country" in n for n in one.notes)
    mixed = analyse_demand([p(1, source_country="in"), p(2, source_country="us"), p(3)], AS_OF)
    assert mixed.countries == {"in": 1, "unknown": 1, "us": 1}
    assert any("more than one country" in n for n in mixed.notes)


def test_empty_input():
    a = analyse_demand([], AS_OF)
    assert a.status == "no_postings" and a.employers == [] and a.newest is None and a.typical_age_days is None
    assert a.contract_time == {} and a.top3_share_pct is None
    assert markdown_section(a)[0] == "## Market demand"


def test_postings_are_not_mutated_and_results_are_deterministic():
    rows = [p(1, "Acme Ltd"), p(2, "Acme"), p(3, "Beta", created="bad")]
    before = copy.deepcopy(rows)
    first = analyse_demand(rows, AS_OF)
    assert rows == before and first.model_dump() == analyse_demand(rows, AS_OF).model_dump()


def test_as_of_is_injected_not_read_from_the_clock():
    rows = [p(1, created="2026-12-10")]
    later = datetime(2027, 3, 1, tzinfo=timezone.utc)
    assert analyse_demand(rows, AS_OF).typical_age_days == 4.0
    assert analyse_demand(rows, later).typical_age_days == 81.0


# ----------------------------------------------------------------------------- report wording
def test_report_wording():
    rows = [p(1, "Acme Pvt Ltd"), p(2, "ACME Private Limited"), p(3, "Beta")]
    a = analyse_demand(rows, AS_OF, fetched_postings=3, total_available=30, max_days_old=30)
    tags = {"volume": {"level": "Low", "n": 3, "reasons": []}}
    text = "\n".join(markdown_section(a, tags))
    assert "typical (middle) age" in text and "at least" in text and "lower bounds" in text
    assert "Confidence: Low (n=3)" in text
    assert "listed as: ACME Private Limited x1; Acme Pvt Ltd x1" in text
    assert "median" not in text  # reserved for the salary section
    assert summary_line(a).startswith("Demand analysis (as of 2026-12-14)")
