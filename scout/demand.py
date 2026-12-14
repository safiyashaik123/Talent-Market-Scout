"""Deterministic demand analysis: employers, posting recency and contract fields. No LLM, no network.

Rules that matter:
  * Only the postings passed in are analysed (the relevant postings of the current run).
  * Time is injected (`as_of`), never read from the clock here, so results are reproducible.
  * Employer names are grouped by a normalised key, but the original spellings are always kept.
  * Contract time/type are reported exactly as Adzuna states them. A missing value is "not stated";
    nothing is inferred from the description, and the working arrangement (remote/hybrid/on-site) is never inferred.
  * When Adzuna reports more matching postings than were fetched, volume figures are lower bounds.
"""
import re
import statistics
import unicodedata
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .analysis_schemas import DemandAnalysis, EmployerStat, VolumeWindow, WeekCount

TOP_EMPLOYERS = 10
WINDOW_DAYS = (7, 14, 30)
MAX_WEEKS = 8
NOT_STATED = "not stated"
WORKING_ARRANGEMENT = "Not provided by Adzuna's fields; not inferred."

_LEGAL_SUFFIXES = frozenset({
    "pvt", "private", "ltd", "limited", "llc", "llp", "inc", "incorporated", "corp", "corporation",
    "plc", "gmbh", "pte", "pty", "lp", "co", "company",
})
_PLACEHOLDERS = frozenset({
    "confidential", "undisclosed", "n a", "na", "none", "unknown", "anonymous", "not disclosed",
    "not specified", "not available", "confidential company", "undisclosed company", "private employer",
    "company confidential", "hidden",
})


# ----------------------------------------------------------------------------- employers
def _key_parts(name: str) -> list[str]:
    text = unicodedata.normalize("NFKC", name).lower().replace("&", " and ")
    return re.sub(r"[^\w]+", " ", text).replace("_", " ").split()


def employer_key(name: Any) -> str:
    """Grouping key for an employer name, or "" when there is no usable name (blank or a placeholder)."""
    if not isinstance(name, str) or not name.strip():
        return ""
    parts = _key_parts(name)
    if " ".join(parts) in _PLACEHOLDERS:
        return ""
    if parts and parts[0] == "the":
        parts = parts[1:]
    stripped = list(parts)
    while len(stripped) > 1 and stripped[-1] in _LEGAL_SUFFIXES:
        stripped.pop()
    key = " ".join(stripped)
    return "" if key in _PLACEHOLDERS else key


# ----------------------------------------------------------------------------- dates
def parse_created(value: Any) -> datetime | None:
    """A timezone-aware UTC datetime, or None. Date-only is accepted, a naive time is treated as UTC."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _as_utc(moment: datetime) -> datetime:
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def _monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


# ----------------------------------------------------------------------------- main entry
def analyse_demand(
    postings: list[dict[str, Any]],
    as_of: datetime,
    *,
    fetched_postings: int | None = None,
    total_available: int | None = None,
    max_days_old: int | None = None,
) -> DemandAnalysis:
    """Demand picture of `postings` (the relevant postings of one run). Never mutates them."""
    today = _as_utc(as_of).date()
    relevant = len(postings)
    fetched = relevant if fetched_postings is None else fetched_postings
    truncated = total_available is not None and total_available > fetched
    notes: list[str] = []

    # ---- employers
    variants: dict[str, Counter[str]] = {}
    unlisted = 0
    for posting in postings:
        key = employer_key(posting.get("company"))
        if not key:
            unlisted += 1
            continue
        variants.setdefault(key, Counter())[" ".join(str(posting["company"]).split())] += 1
    named = relevant - unlisted
    stats: list[EmployerStat] = []
    for key, spellings in variants.items():
        display = sorted(spellings.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        count = sum(spellings.values())
        stats.append(EmployerStat(
            name=display, key=key, count=count, share_pct=round(count * 100 / named, 1),
            variants=dict(sorted(spellings.items(), key=lambda kv: (-kv[1], kv[0]))),
        ))
    stats.sort(key=lambda e: (-e.count, e.name.lower(), e.key))
    top3 = round(sum(e.count for e in stats[:3]) * 100 / named, 1) if named else None
    if unlisted:
        notes.append(f"{unlisted} posting(s) had no usable employer name (blank or a placeholder such as 'Confidential').")

    # ---- recency
    ages: list[int] = []
    created_days: list[date] = []
    unparseable = future = 0
    for posting in postings:
        moment = parse_created(posting.get("created"))
        if moment is None:
            unparseable += 1
            continue
        day = moment.date()
        age = (today - day).days
        if age < 0:
            future += 1
            continue
        ages.append(age)
        created_days.append(day)
    if unparseable:
        notes.append(f"{unparseable} posting(s) had a missing or unreadable posting date and were left out of the recency figures.")
    if future:
        notes.append(f"{future} posting(s) were dated after the analysis date and were left out of the recency figures.")

    windows = [
        VolumeWindow(days=d, count=sum(1 for a in ages if a < d), lower_bound=truncated)
        for d in WINDOW_DAYS if max_days_old is None or d <= max_days_old
    ]
    week_counts: Counter[date] = Counter(_monday(d) for d in created_days)
    this_week = _monday(today)
    first_week = _monday(today - timedelta(days=max_days_old)) if max_days_old is not None else this_week - timedelta(weeks=MAX_WEEKS - 1)
    first_week = max(first_week, this_week - timedelta(weeks=MAX_WEEKS - 1))
    weekly: list[WeekCount] = []
    week = first_week
    while week <= this_week:
        weekly.append(WeekCount(week_start=week.isoformat(), count=week_counts.get(week, 0)))
        week += timedelta(weeks=1)

    # ---- contract fields, exactly as stated
    def tally(field: str) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for posting in postings:
            value = posting.get(field)
            counter[value.strip() if isinstance(value, str) and value.strip() else NOT_STATED] += 1
        return dict(sorted(counter.items(), key=lambda kv: (kv[0] == NOT_STATED, -kv[1], kv[0])))

    contract_time, contract_type = tally("contract_time"), tally("contract_type")
    stated = sum(
        1 for p in postings
        if any(isinstance(p.get(f), str) and p[f].strip() for f in ("contract_time", "contract_type"))
    )

    # ---- scope
    countries: Counter[str] = Counter()
    for posting in postings:
        source = posting.get("source_country")
        countries[source.strip().lower() if isinstance(source, str) and source.strip() else "unknown"] += 1
    if len(countries) > 1:
        notes.append("The analysed postings come from more than one country; employer and recency figures are combined across them.")
    if truncated:
        notes.append(
            f"Adzuna reports {total_available} matching postings but only {fetched} were fetched, "
            "so volume figures are lower bounds."
        )

    return DemandAnalysis(
        status="available" if relevant else "no_postings",
        as_of=today.isoformat(), relevant_postings=relevant, fetched_postings=fetched,
        total_available=total_available, sample_truncated=truncated,
        countries=dict(sorted(countries.items())),
        employers=stats[:TOP_EMPLOYERS], employers_named_postings=named, employers_unlisted_postings=unlisted,
        distinct_employers=len(stats), top3_share_pct=top3,
        parsed_dates=len(ages), unparseable_dates=unparseable, future_dated=future,
        newest=max(created_days).isoformat() if created_days else None,
        oldest=min(created_days).isoformat() if created_days else None,
        typical_age_days=round(statistics.median(ages), 1) if ages else None,
        windows=windows, weekly=weekly,
        contract_time=contract_time if relevant else {}, contract_type=contract_type if relevant else {},
        contract_stated_postings=stated, working_arrangement=WORKING_ARRANGEMENT, notes=notes,
    )


# ----------------------------------------------------------------------------- presentation helpers
def _model(analysis: DemandAnalysis | dict[str, Any]) -> DemandAnalysis:
    return analysis if isinstance(analysis, DemandAnalysis) else DemandAnalysis.model_validate(analysis)


def summary_line(analysis: DemandAnalysis | dict[str, Any]) -> str:
    a = _model(analysis)
    return (
        f"Demand analysis (as of {a.as_of}): status={a.status}; {a.relevant_postings} relevant postings; "
        f"{a.distinct_employers} distinct employers; sample {'truncated' if a.sample_truncated else 'complete'}."
    )


def _conf(confidence: dict[str, Any] | None, key: str) -> str:
    tag = (confidence or {}).get(key)
    return f" Confidence: {tag['level']} (n={tag['n']})." if tag else ""


def _counts(mapping: dict[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in mapping.items())


def markdown_section(analysis: DemandAnalysis | dict[str, Any], confidence: dict[str, Any] | None = None) -> list[str]:
    a = _model(analysis)
    lines = ["## Market demand", f"- Relevant postings analysed in this run: {a.relevant_postings}.{_conf(confidence, 'volume')}"]
    if a.sample_truncated:
        lines.append(
            f"- Adzuna reports {a.total_available} matching postings; {a.fetched_postings} were fetched, "
            "so counts below are lower bounds."
        )
    if a.status == "no_postings":
        return lines
    prefix = "at least " if a.sample_truncated else ""
    if a.windows:
        shown = "; ".join(f"last {w.days} days: {prefix}{w.count}" for w in a.windows)
        lines.append(f"- Posting volume by age ({shown}).")
    if a.parsed_dates:
        lines.append(
            f"- Recency: newest {a.newest}, oldest {a.oldest}; typical (middle) age {a.typical_age_days} days "
            f"at {a.as_of}.{_conf(confidence, 'recency')}"
        )
        lines.append("- Postings per week (week starting Monday): " + ", ".join(f"{w.week_start} {w.count}" for w in a.weekly) + ".")
    if a.employers:
        lines.append(
            f"- Employers: {a.distinct_employers} distinct among {a.employers_named_postings} postings with a named "
            f"employer; the top 3 hold {a.top3_share_pct}% of them.{_conf(confidence, 'employers')}"
        )
        for e in a.employers:
            extra = ""
            if len(e.variants) > 1:
                extra = " (listed as: " + "; ".join(f"{name} x{n}" for name, n in e.variants.items()) + ")"
            lines.append(f"  - {e.name}: {e.count} postings ({e.share_pct}%){extra}")
    lines.append(
        f"- Contract time as stated by Adzuna: {_counts(a.contract_time)}. Contract type as stated: "
        f"{_counts(a.contract_type)}. {a.contract_stated_postings} of {a.relevant_postings} postings state at least "
        f"one of these; missing values are not inferred.{_conf(confidence, 'contract')}"
    )
    lines.append(f"- Working arrangement (remote, hybrid, on-site): {a.working_arrangement}")
    lines += [f"- {note}" for note in a.notes if not note.startswith("Adzuna reports")]  # already stated above
    return lines
