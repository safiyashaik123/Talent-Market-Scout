"""Build, project and render the market brief. Pure functions: no LLM, no network, no wall-clock reads.

`generated_at` is always passed in (the graph node supplies its injected clock), so tests are reproducible and
production output carries the real generation time.

Two detail levels:
  * local_full      : everything, including a per-posting evidence index. For your own machine.
  * aggregate_only  : a structural allow-list. No posting ids, titles, links, locations, descriptions,
                      employer names, predicted-salary ranges or raw run notes. Meant for public samples.
Neither level resolves Adzuna's licensing terms by itself; see the README.
"""
import json
import re
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .brief_schemas import (
    BriefRequest, ClarificationRound, DataQuality, EvidencePosting, HiringOutlook, Insight, MarketBrief,
    OutlookSignal, Recommendations, RunNotes, SalaryBand, SearchSummary, SkillRef, TitleCandidate,
)
from .confidence import markdown_section as confidence_markdown
from .demand import markdown_section as demand_markdown
from .salary import markdown_section as salary_markdown
from .skills import markdown_section as skills_markdown

# ----------------------------------------------------------------------------- hiring-outlook rubric
# Judgement calls, documented in the README. The outlook is a DEMAND-SIDE PROXY: talent supply is not observed.
VOLUME_HIGH = 100          # relevant postings in the sample (the sample is capped by the search target)
FRESH_DAYS = 14            # window used for the freshness signal
FRESH_SHARE_HIGH = 50.0    # percent of dated postings inside that window
BREADTH_EMPLOYERS_HIGH = 15
BREADTH_TOP3_MAX = 50.0    # percent of named postings held by the top 3 employers
OUTLOOK_BASIS = (
    "Demand-side proxy computed from posting data only; it is NOT a measurement of talent supply. "
    "Hard to fill = all 3 demand signals are high, Competitive = 1 or 2, Favourable = none. Thresholds are "
    f"judgement calls: volume needs {VOLUME_HIGH}+ relevant postings (the sample is capped by the search target), "
    f"freshness needs {FRESH_SHARE_HIGH:g}%+ of dated postings from the last {FRESH_DAYS} days, breadth needs "
    f"{BREADTH_EMPLOYERS_HIGH}+ distinct employers with the top 3 holding at most {BREADTH_TOP3_MAX:g}% of named "
    "postings. Confidence is the lowest of the volume, recency and employer tags, never above Medium, and Low "
    "when fewer than 10 postings are relevant."
)

ATTRIBUTION = (
    "Job-market data: The Adzuna API (https://www.adzuna.co.uk). Adzuna is the source of all posting, salary and "
    "vacancy data in this brief."
)
DETAIL_NOTES = {
    "local_full": (
        "Local report with a per-posting evidence index. Do not publish it: Adzuna's terms restrict publishing "
        "listings and require written agreement for uses beyond personal or academic research."
    ),
    "aggregate_only": (
        "Aggregate-only: no individual listing details (ids, titles, links, locations, descriptions), no employer "
        "names and no Adzuna-predicted salary ranges. This does not resolve every Adzuna licensing question."
    ),
}
LIMITATIONS = [
    "One snapshot of Adzuna postings. There is no trend or history, so the hiring outlook cannot say whether "
    "the market is heating up or cooling down.",
    "The hiring outlook is a demand-side proxy; the number of available candidates is not measured.",
    "Descriptions returned by Adzuna are short snippets, so skill counts are lower bounds. Skills come from a "
    "fixed, hand-written catalogue and anything outside it is not reported.",
    "Adzuna is the only source and does not list every posting. Duplicates are removed by title, company and location.",
    "Salary figures assume Adzuna amounts are annual and in the local currency; this is not verified for every "
    "posting. Adzuna-predicted salaries are excluded from the statistics. A posting that has a salary but no "
    "predicted flag from Adzuna is currently treated as not predicted (a known issue awaiting a separate fix).",
    "Employer names are grouped with a heuristic (case, punctuation and legal suffixes are ignored).",
    "Confidence levels use rule-of-thumb thresholds (30+ postings High, 10-29 Medium, fewer Low) and are not "
    "statistical probabilities.",
    "The total number of matches Adzuna reports is the largest count from any single title search, so it is approximate.",
]

_SECRET_PATTERNS = [
    (re.compile(r"(?i)\b(app_key|app_id|api[_-]?key|key|token)=([^&\s]+)"), r"\1=REDACTED"),
    (re.compile(r"AIza[0-9A-Za-z_\-]{20,}"), "REDACTED"),
    (re.compile(r"(?i)\bBearer\s+[0-9A-Za-z._\-]+"), "Bearer REDACTED"),
]
_LEVELS = ("Low", "Medium", "High")


def redact(text: str) -> str:
    """Remove anything that looks like an API key or credential from a message before it is published."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _stamp(moment: datetime) -> str:
    moment = moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)
    return moment.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _fmt(value: float) -> str:
    return f"{int(value):,}" if float(value).is_integer() else f"{value:,.2f}"


def _level(tags: dict[str, Any], key: str) -> str | None:
    tag = tags.get(key)
    return tag["level"] if tag else None


# ----------------------------------------------------------------------------- aggregate-only projection
def _project_salary(value: dict[str, Any]) -> dict[str, Any]:
    value.pop("ids_by_bucket", None)  # posting ids per bucket
    if isinstance(value.get("predicted"), dict):  # publishing Adzuna-predicted estimates needs their own label
        value["predicted"]["observed_min"] = None
        value["predicted"]["observed_max"] = None
    return value


def _project_skills(value: dict[str, Any]) -> dict[str, Any]:
    for kind in ("technical", "soft"):
        for stat in value.get(kind, []):
            stat["supporting_ids"] = []
    return value


def _project_demand(value: dict[str, Any]) -> dict[str, Any]:
    for i, employer in enumerate(value.get("employers", []), 1):
        employer["name"] = f"Employer {i}"
        employer["key"] = f"employer-{i}"
        employer["variants"] = {}
    return value


_PROJECTIONS = {"salary": _project_salary, "skills": _project_skills, "demand": _project_demand}


def _analyses(state: dict[str, Any], aggregate_only: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for state_key, name in (("salary_analysis", "salary"), ("skill_analysis", "skills"),
                            ("demand_analysis", "demand"), ("confidence_tags", "confidence")):
        value = state.get(state_key)
        if value is None:
            continue
        value = deepcopy(value)  # the state is never modified
        if aggregate_only and name in _PROJECTIONS:
            value = _PROJECTIONS[name](value)
        out[name] = value
    return out


# ----------------------------------------------------------------------------- pieces
def _request(state: dict[str, Any]) -> BriefRequest:
    plan = state.get("search_plan") or {}
    return BriefRequest(
        role=state.get("role", "") or "", location=state.get("location", "") or "",
        details=state.get("details", "") or "",
        resolved_role=state.get("resolved_role") or state.get("role", "") or "",
        resolved_location=state.get("resolved_location") or state.get("location", "") or "",
        country=plan.get("country_code", "") or "", title_variants=list(plan.get("title_variants", []) or []),
        max_days_old=plan.get("max_days_old"),
    )


def _data_quality(state: dict[str, Any], analyses: dict[str, Any]) -> DataQuality:
    errors = [redact(str(e)) for e in state.get("fetch_errors") or []]
    demand = analyses.get("demand") or {}
    skills = analyses.get("skills") or {}
    stats = state.get("relevance_stats") or {}
    share = None
    if stats.get("relevant"):
        share = round(stats.get("kept_unverified", 0) * 100 / stats["relevant"], 1)
    warnings: list[str] = []
    if errors:
        warnings.append(
            f"{len(errors)} search call(s) failed during this run, so the sample may under-represent the market."
        )
    if demand.get("sample_truncated"):
        warnings.append("Adzuna reports more matching postings than were fetched; volume figures are lower bounds.")
    if share:
        warnings.append(f"{share}% of relevant postings were kept without a successful model title check.")
    note = (skills.get("evidence") or {}).get("note", "")
    if note:
        warnings.append(note)
    return DataQuality(
        partial_fetch_failure=bool(errors), fetch_errors=errors, sample_truncated=bool(demand.get("sample_truncated")),
        unverified_relevance_share_pct=share, description_note=note, warnings=warnings,
    )


def _run_notes(state: dict[str, Any], aggregate_only: bool) -> RunNotes:
    plan = state.get("search_plan") or {}
    stats = state.get("relevance_stats") or {}
    relevant = len(state.get("relevant_postings") or [])
    fetched = len(state.get("postings") or [])
    rounds = [
        ClarificationRound(round=int(r.get("round", i)), questions=[str(q) for q in r.get("questions", [])],
                           answer=str(r.get("answer", "")))
        for i, r in enumerate(state.get("clarification_answers") or [], 1)
    ]
    assumptions = [n[len("Assumption: "):] for n in state.get("run_notes") or [] if n.startswith("Assumption: ")]
    search = SearchSummary(
        fetched=fetched, relevant=relevant, excluded_by_rules=int(stats.get("excluded_rule", 0)),
        excluded_after_model_review=int(stats.get("excluded_llm", 0)), kept_unverified=int(stats.get("kept_unverified", 0)),
        broaden_rounds=int(state.get("retry_count", 0) or 0), adzuna_reported_matches=state.get("total_available") or None,
        country=plan.get("country_code", "") or "", where=plan.get("where", "") or "", max_days_old=plan.get("max_days_old"),
    )
    if aggregate_only:  # rebuilt from counts: the raw notes quote listing titles
        notes = [
            f"{fetched} unique postings fetched; {relevant} judged relevant to the requested role "
            f"({search.excluded_by_rules} excluded by rules, {search.excluded_after_model_review} after model review).",
            f"The search was broadened {search.broaden_rounds} time(s).",
            "Salary, skill, demand and confidence analyses are deterministic code; no LLM wrote any figure.",
        ]
    else:
        notes = [str(n) for n in state.get("run_notes") or []]
    return RunNotes(questions_asked=rounds, assumptions=assumptions, search=search, notes=notes)


def _insights(analyses: dict[str, Any], relevant: int, tags: dict[str, Any]) -> list[Insight]:
    demand, salary, skills = analyses.get("demand") or {}, analyses.get("salary") or {}, analyses.get("skills") or {}
    out: list[Insight] = []

    def add(key: str, text: str, n: int, tag_key: str | None) -> None:
        out.append(Insight(id=key, text=text, n=n, confidence=_level(tags, tag_key) if tag_key else None,
                           confidence_key=tag_key if tag_key and tag_key in tags else None))

    fetched = demand.get("fetched_postings", 0)
    text = f"{relevant} postings relevant to the requested role were analysed ({fetched} unique postings fetched)."
    if demand.get("total_available"):
        text += f" Adzuna reports about {demand['total_available']} matches in total (approximate)."
    if demand.get("sample_truncated"):
        text += " Counts are lower bounds because the sample is smaller than what Adzuna reports."
    add("volume", text, relevant, "volume")

    parsed = demand.get("parsed_dates", 0)
    if parsed:
        windows = demand.get("windows") or []
        window = next((w for w in windows if w["days"] == FRESH_DAYS), windows[-1] if windows else None)
        age = f"The typical (middle) age is {demand['typical_age_days']} days."
        if window:
            prefix = "at least " if window["lower_bound"] else ""
            text = f"{prefix}{window['count']} of {parsed} dated postings are from the last {window['days']} days. {age}"
            text = text[0].upper() + text[1:]
        else:
            text = f"{parsed} postings have a readable date. {age}"
        add("recency", text, parsed, "recency")

    named = demand.get("employers_named_postings", 0)
    if named:
        add("employers", f"{demand['distinct_employers']} distinct employers are hiring among the {named} postings with a "
                         f"named employer; the top 3 account for {demand['top3_share_pct']}% of them.", named, "employers")

    if salary:
        counts, stats = salary.get("counts") or {}, salary.get("stats")
        eligible = counts.get("eligible", 0)
        coverage = salary.get("coverage_pct")
        share = f" {coverage}% of relevant postings disclose a usable range." if coverage is not None else ""
        if stats:
            cur = salary.get("currency") or ""
            text = (f"Advertised, non-predicted salary midpoints: median {cur} {_fmt(stats['median'])}; middle 50% "
                    f"{cur} {_fmt(stats['p25'])} to {cur} {_fmt(stats['p75'])} per year (annual assumed), based on "
                    f"{stats['n']} postings.{share}")
        else:
            text = f"Salary statistics are withheld: {salary.get('reason', '')}{share}"
        add("salary", text, eligible, "salary")

    if skills.get("status") == "available":
        tech = ", ".join(f"{s['name']} (at least {s['pct']}%)" for s in skills.get("technical", [])[:5])
        text = "Most frequently mentioned technical skills, as lower bounds from description snippets: " + (tech or "none")
        soft = ", ".join(f"{s['name']} (at least {s['pct']}%)" for s in skills.get("soft", [])[:2])
        if soft:
            text += f". Soft skills named most often: {soft}"
        add("skills", text + ".", skills.get("analysable_postings", 0), "skills")
    elif skills:
        add("skills", f"Skills could not be analysed: {skills.get('reason', '')}", skills.get("analysable_postings", 0), None)

    if demand:
        stated = demand.get("contract_stated_postings", 0)
        add("contract", f"{stated} of {relevant} postings state a contract time or type; the working arrangement "
                        "(remote, hybrid, on-site) is not provided by Adzuna and is not inferred.", stated, "contract")
    return out


def _recommendations(state: dict[str, Any], analyses: dict[str, Any], tags: dict[str, Any],
                     aggregate_only: bool) -> Recommendations:
    salary, skills = analyses.get("salary") or {}, analyses.get("skills") or {}
    role = state.get("resolved_role") or state.get("role", "") or ""
    if aggregate_only:
        title, candidates = role, []
        note = "Individual listing titles are omitted in aggregate-only briefs; the requested role is shown."
    else:
        seen: dict[str, Counter] = {}
        for p in state.get("relevant_postings") or []:
            title_text = " ".join(str(p.get("title") or "").split())
            if title_text:
                seen.setdefault(title_text.lower(), Counter())[title_text] += 1
        ranked = sorted(((sum(c.values()), sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]) for c in seen.values()),
                        key=lambda t: (-t[0], t[1].lower()))
        candidates = [TitleCandidate(title=t, count=n) for n, t in ranked[:3]]
        title = candidates[0].title if candidates else role
        note = "The most common title among the relevant postings is suggested; check it against your own level and scope."
    stats = salary.get("stats")
    band = SalaryBand(
        status=salary.get("status", "no_salary_data"), currency=salary.get("currency"),
        low=stats["p25"] if stats else None, median=stats["median"] if stats else None,
        high=stats["p75"] if stats else None, n=(salary.get("counts") or {}).get("eligible", 0),
        coverage_pct=salary.get("coverage_pct"), confidence=_level(tags, "salary"),
        note="" if stats else salary.get("reason", "No salary analysis is available."),
    )
    top: list[SkillRef] = []
    for kind, limit in (("technical", 5), ("soft", 2)):
        for s in (skills.get(kind) or [])[:limit]:
            top.append(SkillRef(name=s["name"], kind=kind, count=s["count"], pct=s["pct"],
                                confidence=_level(tags, f"skill:{s['id']}")))
    return Recommendations(
        suggested_title=title, title_candidates=candidates, title_note=note, salary_band=band, top_skills=top,
        skills_note="Counts are lower bounds from description snippets, and skills come from a fixed catalogue.",
    )


def _outlook(analyses: dict[str, Any], relevant: int, tags: dict[str, Any]) -> HiringOutlook:
    demand = analyses.get("demand") or {}
    parsed = demand.get("parsed_dates", 0)
    window = next((w for w in demand.get("windows") or [] if w["days"] == FRESH_DAYS), None)
    if window and parsed:
        share = round(window["count"] * 100 / parsed, 1)
        fresh = OutlookSignal(name="freshness", high=share >= FRESH_SHARE_HIGH, value=share,
                              threshold=f"{FRESH_SHARE_HIGH:g}% or more from the last {FRESH_DAYS} days",
                              detail=f"{share}% of {parsed} dated postings are from the last {FRESH_DAYS} days")
    else:
        fresh = OutlookSignal(name="freshness", high=False, value=None,
                              threshold=f"{FRESH_SHARE_HIGH:g}% or more from the last {FRESH_DAYS} days",
                              detail="not available (no readable dates or no 14-day window)")
    distinct, top3 = demand.get("distinct_employers", 0), demand.get("top3_share_pct")
    breadth = OutlookSignal(
        name="employer breadth", high=distinct >= BREADTH_EMPLOYERS_HIGH and top3 is not None and top3 <= BREADTH_TOP3_MAX,
        value=float(distinct),
        threshold=f"{BREADTH_EMPLOYERS_HIGH}+ employers and top 3 at most {BREADTH_TOP3_MAX:g}%",
        detail=f"{distinct} distinct employers" + (f", top 3 hold {top3}%" if top3 is not None else ""),
    )
    volume = OutlookSignal(name="volume", high=relevant >= VOLUME_HIGH, value=float(relevant),
                           threshold=f"{VOLUME_HIGH} or more relevant postings", detail=f"{relevant} relevant postings")
    signals = [volume, fresh, breadth]
    high = sum(s.high for s in signals)
    label = "Hard to fill" if high == 3 else "Competitive" if high else "Favourable"

    levels = [_LEVELS.index(tags[k]["level"]) for k in ("volume", "recency", "employers") if k in tags]
    confidence = _LEVELS[min(levels + [1])] if levels else "Low"  # never above Medium
    if relevant < 10:
        confidence = "Low"
    parts = "; ".join(f"{s.name} {'high' if s.high else 'not high'} ({s.detail})" for s in signals)
    reason = (f"{high} of 3 demand-side signals are high: {parts}. This is a proxy from posting data only; "
              "talent supply was not measured.")
    return HiringOutlook(label=label, reason=reason, high_signals=high, signals=signals,  # type: ignore[arg-type]
                         confidence=confidence, basis=OUTLOOK_BASIS)  # type: ignore[arg-type]


def _summary(request: BriefRequest, analyses: dict[str, Any], relevant: int, outlook: HiringOutlook) -> str:
    demand, salary = analyses.get("demand") or {}, analyses.get("salary") or {}
    where = request.resolved_location or request.location
    first = f"For {request.resolved_role or request.role} in {where}, {relevant} relevant Adzuna postings were analysed"
    first += f" from {demand['distinct_employers']} distinct employers." if demand.get("distinct_employers") else "."
    stats = salary.get("stats")
    if stats:
        cur = salary.get("currency") or ""
        second = (f"Advertised pay (non-predicted, {stats['n']} postings) has a middle 50% of {cur} {_fmt(stats['p25'])} "
                  f"to {cur} {_fmt(stats['p75'])} per year (annual assumed).")
    else:
        second = "There is not enough advertised salary data to show a pay band."
    third = f"Hiring outlook: {outlook.label}, a demand-side proxy with {outlook.confidence} confidence."
    return " ".join([first, second, third])


def _evidence(state: dict[str, Any]) -> list[EvidencePosting]:
    out = []
    for p in state.get("relevant_postings") or []:
        url = str(p.get("url") or "")
        out.append(EvidencePosting(
            id=str(p.get("id", "")), title=str(p.get("title") or ""), company=str(p.get("company") or ""),
            location=str(p.get("location") or ""), category=str(p.get("category") or ""),
            created=str(p.get("created") or ""), url=url if url.lower().startswith(("http://", "https://")) else "",
        ))
    return sorted(out, key=lambda e: (e.id, e.title, e.company))


# ----------------------------------------------------------------------------- main entry
def build_brief(state: dict[str, Any], generated_at: datetime, aggregate_only: bool = False) -> MarketBrief:
    """Assemble the brief from the final graph state. Never modifies `state`."""
    request = _request(state)
    level = "aggregate_only" if aggregate_only else "local_full"
    tags = state.get("confidence_tags") or {}
    relevant = len(state.get("relevant_postings") or [])
    analyses = _analyses(state, aggregate_only)
    common = dict(
        schema_version="1", detail_level=level, generated_at=_stamp(generated_at), request=request,
        run_notes=_run_notes(state, aggregate_only), data_quality=_data_quality(state, analyses),
        limitations=list(LIMITATIONS), attribution=ATTRIBUTION, detail_note=DETAIL_NOTES[level],
    )
    if state.get("fatal_error") or not state.get("demand_analysis") or not relevant:
        reason = state.get("fatal_error") or "No relevant job postings were available to analyse."
        return MarketBrief(status="failed", summary=f"No market brief could be produced: {reason}",
                           failure_reason=reason, **common)  # type: ignore[arg-type]
    outlook = _outlook(analyses, relevant, tags)
    return MarketBrief(
        status="ok", summary=_summary(request, analyses, relevant, outlook),
        insights=_insights(analyses, relevant, tags),
        recommendations=_recommendations(state, analyses, tags, aggregate_only), hiring_outlook=outlook,
        analyses=analyses, evidence=None if aggregate_only else _evidence(state), **common,  # type: ignore[arg-type]
    )


# ----------------------------------------------------------------------------- Markdown
def render_markdown(brief: MarketBrief | dict[str, Any]) -> str:
    """Readable Markdown (ASCII only, so a Windows console prints it). Reuses the existing section renderers."""
    b = brief if isinstance(brief, MarketBrief) else MarketBrief.model_validate(brief)
    tags = b.analyses.get("confidence") or {}
    req = b.request
    title = f"{req.resolved_role or req.role}, {req.resolved_location or req.location}"
    lines = [f"# Talent market brief: {title}" if b.status == "ok" else f"# Talent market brief could not be produced: {title}",
             "", f"Generated: {b.generated_at} | Status: {b.status} | Detail level: {b.detail_level}", ""]
    for warning in b.data_quality.warnings:
        lines.append(f"> WARNING: {warning}")
    if b.data_quality.warnings:
        lines.append("")
    lines += ["## Summary", b.summary, ""]

    if b.status == "ok":
        lines.append("## Insights")
        for i in b.insights:
            tag = f"confidence: {i.confidence}; n={i.n}" if i.confidence else f"no confidence tag; n={i.n}"
            lines.append(f"- {i.text} ({tag})")
        rec, band = b.recommendations, b.recommendations.salary_band  # type: ignore[union-attr]
        lines += ["", "## Recommendations", f"- Suggested job title: **{rec.suggested_title}**. {rec.title_note}"]  # type: ignore[union-attr]
        if rec.title_candidates:  # type: ignore[union-attr]
            lines.append("  - Common titles: " + "; ".join(f"{c.title} ({c.count})" for c in rec.title_candidates))  # type: ignore[union-attr]
        if band.low is not None and band.high is not None:
            cur = band.currency or ""
            lines.append(f"- Suggested salary band: {cur} {_fmt(band.low)} to {cur} {_fmt(band.high)} per year (annual assumed; "
                         f"25th to 75th percentile of advertised, non-predicted midpoints; median {cur} {_fmt(band.median or 0)}; "
                         f"n={band.n}; confidence: {band.confidence or 'untagged'}).")
        else:
            lines.append(f"- Suggested salary band: not available. {band.note}")
        skills = "; ".join(f"{s.name} (at least {s.pct}%, {s.confidence or 'untagged'})" for s in rec.top_skills)  # type: ignore[union-attr]
        lines.append(f"- Skills to lead the job description with: {skills or 'none identified'}. {rec.skills_note}")  # type: ignore[union-attr]
        o = b.hiring_outlook
        lines += ["", "## Hiring outlook", f"**{o.label}** (confidence: {o.confidence}). {o.reason}"]  # type: ignore[union-attr]
        lines += [f"- Signal {s.name}: {'high' if s.high else 'not high'}; needs {s.threshold}; observed {s.detail}." for s in o.signals]  # type: ignore[union-attr]
        lines.append(f"- {o.basis}")  # type: ignore[union-attr]

    rn = b.run_notes
    lines += ["", "## Run notes", "- Questions asked and answers given:"]
    if rn.questions_asked:
        for r in rn.questions_asked:
            lines.append(f"  - Round {r.round}: {' | '.join(r.questions)} -> Answer: {r.answer or '(blank)'}")
    else:
        lines.append("  - No clarification was needed.")
    lines += [f"- Assumption: {a}" for a in rn.assumptions]
    s = rn.search
    lines.append(f"- Postings: {s.fetched} fetched, {s.relevant} relevant; search broadened {s.broaden_rounds} time(s).")
    lines += [f"- {n}" for n in rn.notes]

    dq = b.data_quality
    lines += ["", "## Data quality"]
    lines.append(f"- Partial fetch failure: {'YES' if dq.partial_fetch_failure else 'no'}.")
    lines += [f"- Fetch error: {e}" for e in dq.fetch_errors]
    lines += [f"- {w}" for w in dq.warnings if not w.startswith(f"{len(dq.fetch_errors)} search call")]
    if b.status == "failed":
        lines += ["", "## Reason", b.failure_reason]

    if b.status == "ok":
        lines += ["", "## Detailed analysis", "The figures above come from these deterministic sections.", ""]
        if "demand" in b.analyses:
            lines += demand_markdown(b.analyses["demand"], tags) + [""]
        if "salary" in b.analyses:
            lines += salary_markdown(b.analyses["salary"]) + [""]
        if "skills" in b.analyses:
            lines += skills_markdown(b.analyses["skills"], tags) + [""]
        if tags:
            lines += confidence_markdown(tags)

    lines += ["", "## Limitations"] + [f"- {x}" for x in b.limitations]
    if b.evidence is not None:
        lines += ["", "## Evidence (local only)"]
        lines += [f"- {e.id} | {e.title} | {e.company} | {e.location} | {e.created} | {e.url or 'no link'}" for e in b.evidence]
    lines += ["", "## Attribution and detail level", f"- {b.attribution}", f"- {b.detail_note}", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- files
def brief_json(brief: MarketBrief | dict[str, Any]) -> str:
    data = brief.model_dump(mode="json") if isinstance(brief, MarketBrief) else brief
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def check_out_dir(out_dir: str | Path, aggregate_only: bool) -> Path:
    """Refuse to put a full-detail local report where it would be committed as a public sample."""
    path = Path(out_dir)
    if not aggregate_only and any(part.lower() == "samples" for part in path.parts):
        raise ValueError(
            f"'{path}' is a samples folder. Full-detail briefs contain per-posting data and must not be published; "
            "add --aggregate-only or write to another folder such as output/."
        )
    return path


def write_brief_files(out_dir: str | Path, brief: dict[str, Any], markdown: str) -> list[Path]:
    """Write brief.json and brief.md as UTF-8 with LF newlines (identical bytes on Windows and Linux)."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in (("brief.json", brief_json(brief)), ("brief.md", markdown if markdown.endswith("\n") else markdown + "\n")):
        target = folder / name
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        written.append(target)
    return written
