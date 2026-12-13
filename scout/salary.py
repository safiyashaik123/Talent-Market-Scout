"""Deterministic salary analysis: no LLM, no network, no randomness, no mutation of the postings.

What is counted, in order (each relevant posting lands in exactly ONE bucket):
  1. country_unknown / other_country : the posting was not requested from the country being analysed
  2. no_salary                       : neither salary_min nor salary_max present
  3. predicted                       : Adzuna's own prediction (salary_is_predicted true). Reported
                                       separately, NEVER part of the statistics
     unknown_predicted_flag          : has a salary but the flag is missing/unreadable, so it cannot be
                                       treated as non-predicted
  4. incomplete / invalid / reversed : non-predicted but unusable (one end missing; non-numeric, not
                                       finite or not positive; min greater than max)
  5. eligible                        : non-predicted, both ends present, positive, min <= max

Only `eligible` postings feed the statistics, and only when there are at least `min_records` of them.
Currency and period are NOT converted or inferred: see UNITS_ASSUMPTION and CURRENCY_BY_COUNTRY.
"""
import math
import statistics
from collections import Counter
from typing import Any

from .schemas import PredictedSalarySummary, SalaryAnalysis, SalaryCounts, SalaryStats

MIN_ELIGIBLE = 5

METHOD = (
    "Midpoint (salary_min + salary_max) / 2 per eligible posting; median; 25th and 75th percentiles by "
    "linear interpolation (Python statistics.quantiles, method='inclusive')."
)

# ----------------------------------------------------------------------------- currency
# ISO 4217 currency of each country, as given by Unicode CLDR territory data. The table is cross-checked
# against CLDR (through the Babel package) in tests/test_salary.py, and its keys must equal
# ADZUNA_COUNTRIES. A country that is missing here gets status `currency_unknown` and no statistics.
# NOTE: Adzuna does not publish a currency per country. That Adzuna reports salaries in the LOCAL currency
# is an assumption (see UNITS_ASSUMPTION), not something this table proves.
CURRENCY_BY_COUNTRY: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR",
    "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}
CURRENCY_SOURCE = (
    "ISO 4217 currency of the country (Unicode CLDR territory data). "
    "Adzuna reporting in this local currency is an assumption."
)

# ----------------------------------------------------------------------------- units assumption
# Countries whose listings were inspected by hand (listing page compared with the API values).
INSPECTED_COUNTRIES = frozenset({"in", "us"})
UNITS_ASSUMPTION = (
    "Assumption: Adzuna salary_min and salary_max are treated as ANNUAL amounts in the country's local "
    "currency. This is not verified for every posting, and the Adzuna documentation reviewed does not state "
    "the period or currency of these fields. It rests on 5 manually inspected listings (India and the US): "
    "INR 10,000-20,000 per month appeared in the API as 120,000-240,000, and $95-$101.05 per hour as "
    "197,600-210,184 (two listings showed a conversion, two were already annual, one gave no period). "
    "No conversion is applied here."
)

BUCKETS = (
    "eligible", "predicted", "no_salary", "incomplete", "invalid", "reversed",
    "unknown_predicted_flag", "other_country", "country_unknown",
)


# ----------------------------------------------------------------------------- field readers
def _absent(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _number(value: Any) -> float | None:
    """A finite number, else None. bool is rejected (True == 1 in Python); strings are not parsed."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _range_state(posting: dict[str, Any]) -> tuple[str, float | None, float | None]:
    """('no_salary'|'incomplete'|'invalid'|'reversed'|'valid', low, high). low/high only when valid."""
    raw_lo, raw_hi = posting.get("salary_min"), posting.get("salary_max")
    lo_absent, hi_absent = _absent(raw_lo), _absent(raw_hi)
    if lo_absent and hi_absent:
        return "no_salary", None, None
    if lo_absent or hi_absent:
        return "incomplete", None, None
    lo, hi = _number(raw_lo), _number(raw_hi)
    if lo is None or hi is None or lo <= 0 or hi <= 0:
        return "invalid", None, None
    if lo > hi:
        return "reversed", None, None
    return "valid", lo, hi


_TRUE = {"1", "true", "yes", "y"}
_FALSE = {"0", "false", "no", "n"}


def _predicted_flag(value: Any) -> bool | None:
    """True = predicted by Adzuna, False = not predicted, None = missing/unreadable (never assumed False)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
    return None


def _country(value: Any) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


# ----------------------------------------------------------------------------- main entry
def analyse_salary(postings: list[dict[str, Any]], country: str, min_records: int = MIN_ELIGIBLE) -> SalaryAnalysis:
    """Analyse the salaries of `postings` that were requested from `country`. Never mutates `postings`."""
    if min_records < 2:
        raise ValueError("min_records must be at least 2 (percentiles need two or more values)")
    target = _country(country)

    ids: dict[str, list[str]] = {bucket: [] for bucket in BUCKETS}
    other_countries: Counter[str] = Counter()
    midpoints: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    predicted_valid: list[tuple[float, float]] = []

    for posting in postings:
        pid = str(posting.get("id", ""))
        source = _country(posting.get("source_country"))
        if not source:
            bucket = "country_unknown"
        elif source != target:
            bucket = "other_country"
            other_countries[source] += 1
        else:
            state, lo, hi = _range_state(posting)
            if state == "no_salary":
                bucket = "no_salary"
            else:
                flag = _predicted_flag(posting.get("salary_is_predicted"))
                if flag is None:
                    bucket = "unknown_predicted_flag"
                elif flag:
                    bucket = "predicted"
                    if state == "valid":
                        predicted_valid.append((lo, hi))  # type: ignore[arg-type]
                elif state != "valid":
                    bucket = state  # incomplete | invalid | reversed
                else:
                    bucket = "eligible"
                    midpoints.append((lo + hi) / 2)  # type: ignore[operator]
                    lows.append(lo)  # type: ignore[arg-type]
                    highs.append(hi)  # type: ignore[arg-type]
        ids[bucket].append(pid)

    relevant = len(postings)
    counts = SalaryCounts(
        relevant_postings=relevant,
        other_country_breakdown=dict(sorted(other_countries.items())),
        **{bucket: len(ids[bucket]) for bucket in BUCKETS},
    )
    eligible = counts.eligible
    currency = CURRENCY_BY_COUNTRY.get(target)

    stats: SalaryStats | None = None
    if currency is None:
        status = "currency_unknown"
        reason = (
            f"No documented currency for country '{target}'." if target else "No country was recorded for this analysis."
        ) + " Salary figures are withheld because they could not be labelled."
    elif eligible >= min_records:
        status = "available"
        reason = f"{eligible} of {relevant} relevant postings have a valid, non-predicted salary range."
        q1, _median, q3 = statistics.quantiles(midpoints, n=4, method="inclusive")
        stats = SalaryStats(
            n=eligible,
            median=round(statistics.median(midpoints), 2),
            p25=round(q1, 2),
            p75=round(q3, 2),
            observed_min=min(lows),
            observed_max=max(highs),
            method=METHOD,
        )
    elif eligible > 0:
        status = "insufficient_sample"
        reason = (
            f"Only {eligible} relevant posting(s) have a valid, non-predicted salary range; "
            f"at least {min_records} are needed before statistics are shown."
        )
    else:
        status = "no_salary_data"
        reason = (
            "There are no relevant postings to analyse."
            if relevant == 0
            else "No relevant posting has a valid, non-predicted salary range."
        )

    predicted = PredictedSalarySummary(count=counts.predicted, valid_range_count=len(predicted_valid))
    if currency is not None and predicted_valid:  # a range without a known currency would mislead
        predicted.observed_min = min(lo for lo, _ in predicted_valid)
        predicted.observed_max = max(hi for _, hi in predicted_valid)

    notes: list[str] = []
    if currency is not None and target not in INSPECTED_COUNTRIES:
        notes.append(
            f"Salary units were not manually inspected for country '{target}' "
            f"(inspected: {', '.join(sorted(INSPECTED_COUNTRIES))}); treat these figures with extra caution."
        )
    if counts.predicted > eligible and relevant:
        notes.append(
            f"Predicted salaries ({counts.predicted}) outnumber non-predicted usable ones ({eligible}); "
            "the statistics describe only the non-predicted postings."
        )
    if counts.other_country:
        notes.append(f"{counts.other_country} posting(s) from other countries were not analysed or pooled.")
    if counts.country_unknown:
        notes.append(f"{counts.country_unknown} posting(s) had no recorded request country and were excluded.")
    if counts.unknown_predicted_flag:
        notes.append(
            f"{counts.unknown_predicted_flag} posting(s) had a salary but no readable predicted flag "
            "and were excluded."
        )

    return SalaryAnalysis(
        status=status,
        reason=reason,
        country=target,
        currency=currency,
        currency_source=CURRENCY_SOURCE if currency else "",
        units_assumption=UNITS_ASSUMPTION,
        units_inspected=target in INSPECTED_COUNTRIES,
        min_records=min_records,
        counts=counts,
        coverage_pct=round(eligible * 100 / relevant, 1) if relevant else None,
        stats=stats,
        predicted=predicted,
        ids_by_bucket=ids,
        notes=notes,
    )


# ----------------------------------------------------------------------------- presentation helpers
def _model(analysis: SalaryAnalysis | dict[str, Any]) -> SalaryAnalysis:
    return analysis if isinstance(analysis, SalaryAnalysis) else SalaryAnalysis.model_validate(analysis)


def _fmt(value: float) -> str:
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.2f}"


def summary_line(analysis: SalaryAnalysis | dict[str, Any]) -> str:
    """One line for the run notes."""
    a = _model(analysis)
    return (
        f"Salary analysis ({a.country.upper() or 'no country'}, {a.currency or 'currency unknown'}, annual assumed): "
        f"status={a.status}; {a.counts.eligible} of {a.counts.relevant_postings} relevant postings eligible; "
        f"{a.counts.predicted} predicted salaries reported separately."
    )


def markdown_section(analysis: SalaryAnalysis | dict[str, Any]) -> list[str]:
    """Markdown lines for the report. Wording keeps predicted and non-predicted salaries apart."""
    a = _model(analysis)
    cur = a.currency or ""
    lines = ["## Salary analysis", f"- Status: **{a.status}**. {a.reason}"]
    if a.coverage_pct is not None:
        lines.append(f"- Coverage: {a.coverage_pct}% of relevant postings have a usable non-predicted salary range.")
    if a.stats:
        s = a.stats
        lines += [
            f"- Currency and period: {cur}, annual (assumed).",
            f"- Midpoint salary, non-predicted postings only (n={s.n}): median {cur} {_fmt(s.median)}; "
            f"middle 50% (25th to 75th percentile) {cur} {_fmt(s.p25)} to {_fmt(s.p75)}.",
            f"- Raw advertised ranges in this sample span {cur} {_fmt(s.observed_min)} to {cur} {_fmt(s.observed_max)}.",
        ]
    p = a.predicted
    if p.count:
        text = f"- Adzuna-predicted salaries, reported separately and NOT in the figures above: {p.count} posting(s)"
        if p.valid_range_count and p.observed_min is not None and p.observed_max is not None:
            text += (
                f"; {p.valid_range_count} with a valid range, observed range "
                f"{cur} {_fmt(p.observed_min)} to {cur} {_fmt(p.observed_max)}"
            )
        lines.append(text + ". These are estimates, not advertised pay.")
    c = a.counts
    # Country and flag exclusions are explained in `notes`, so they are not repeated here.
    excluded = [
        (c.no_salary, "no salary"), (c.incomplete, "incomplete range"),
        (c.invalid, "invalid values"), (c.reversed, "reversed range"),
    ]
    shown = ", ".join(f"{n} {label}" for n, label in excluded if n)
    if shown:
        lines.append(f"- Not used in the statistics: {shown}.")
    lines += [f"- {note}" for note in a.notes]
    if a.stats:  # a method only makes sense when something was computed
        lines.append(f"- Method: {a.stats.method}")
    lines.append(f"- {a.units_assumption}")
    return lines
