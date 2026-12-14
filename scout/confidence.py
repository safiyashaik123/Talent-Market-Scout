"""Deterministic Low / Medium / High confidence tags. No LLM.

A tag says how much evidence stands behind an insight. It is NOT a statistical probability.

Final level = the LOWEST of
  * a size level from the number n of supporting postings (rule-of-thumb thresholds, not statistical ones):
        n >= 30 High, 10 <= n < 30 Medium, n < 10 Low
  * caps for evidence quality (each states why, worded "limit: ..."):
        - the run has few relevant postings (< 10 Low, < settings.min_postings Medium)
        - more than 20% of the relevant postings were kept without a model title check (Medium)
        - the evidence covers few of the relevant postings (< 50% Medium, < 25% Low)
        - the fetched sample is smaller than what Adzuna reports (volume and recency: Medium)
        - skills: always Medium (description snippets), Low/Medium when the catalogue covers few postings
        - salary: always Medium (the annual-amounts assumption is unverified)
An insight that is unavailable (no salary statistics, no skills) gets no tag at all.
"""
from typing import Any

from .analysis_schemas import ConfidenceTag

LEVELS = ("Low", "Medium", "High")
HIGH_AT = 30
MEDIUM_AT = 10
FEW_RELEVANT = 10
UNVERIFIED_SHARE_LIMIT = 0.20
COVERAGE_LOW = 0.25
COVERAGE_MEDIUM = 0.50

Cap = tuple[int, str]  # (maximum level index, reason)


def size_level(n: int) -> int:
    return 2 if n >= HIGH_AT else 1 if n >= MEDIUM_AT else 0


def _tag(n: int, caps: list[Cap], what: str) -> ConfidenceTag:
    size = size_level(n)
    level = min([size] + [index for index, _ in caps])
    reasons = [
        f"{what}: n={n}. Size thresholds are rule-of-thumb: {HIGH_AT}+ High, {MEDIUM_AT}-{HIGH_AT - 1} Medium, "
        f"under {MEDIUM_AT} Low."
    ]
    reasons += [reason for index, reason in caps if index < size]  # only limits that actually lowered the level
    return ConfidenceTag(level=LEVELS[level], n=n, reasons=reasons)  # type: ignore[arg-type]


def _coverage_cap(n: int, relevant: int, what: str) -> Cap | None:
    if relevant <= 0:
        return None
    share = n / relevant
    text = f"limit: {what} covers {n} of {relevant} relevant postings ({round(share * 100, 1)}%)"
    if share < COVERAGE_LOW:
        return 0, f"{text}, under {int(COVERAGE_LOW * 100)}%."
    if share < COVERAGE_MEDIUM:
        return 1, f"{text}, under {int(COVERAGE_MEDIUM * 100)}%."
    return None


def _global_caps(relevant: int, min_postings: int, relevance_stats: dict[str, Any] | None) -> list[Cap]:
    caps: list[Cap] = []
    if relevant < FEW_RELEVANT:
        caps.append((0, f"limit: only {relevant} relevant postings (fewer than {FEW_RELEVANT})."))
    elif relevant < min_postings:
        caps.append((1, f"limit: only {relevant} relevant postings (fewer than the minimum of {min_postings})."))
    stats = relevance_stats or {}
    kept, total = stats.get("kept_unverified", 0), stats.get("relevant", 0)
    if total and kept / total > UNVERIFIED_SHARE_LIMIT:
        caps.append((1, f"limit: {kept} of {total} relevant postings ({round(kept * 100 / total, 1)}%) were kept "
                        "without a successful title check by the relevance model (over 20%)."))
    return caps


def assign_confidence(
    *,
    relevant: int,
    min_postings: int,
    relevance_stats: dict[str, Any] | None,
    demand: dict[str, Any] | None,
    salary: dict[str, Any] | None,
    skills: dict[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """{tag key: ConfidenceTag as dict}. Keys: volume, employers, recency, contract, salary, skills, skill:<id>."""
    base = _global_caps(relevant, min_postings, relevance_stats)
    tags: dict[str, ConfidenceTag] = {}

    if demand and demand.get("status") == "available":
        truncated = bool(demand.get("sample_truncated"))
        partial: list[Cap] = (
            [(1, "limit: Adzuna reports more matching postings than were fetched, so this is a partial sample.")]
            if truncated else []
        )
        tags["volume"] = _tag(relevant, base + partial, "Relevant postings")
        named = demand.get("employers_named_postings", 0)
        if named:
            caps = base + [c for c in [_coverage_cap(named, relevant, "named employers")] if c]
            tags["employers"] = _tag(named, caps, "Postings with a named employer")
        parsed = demand.get("parsed_dates", 0)
        if parsed:
            caps = base + partial + [c for c in [_coverage_cap(parsed, relevant, "readable posting dates")] if c]
            tags["recency"] = _tag(parsed, caps, "Postings with a readable date")
        stated = demand.get("contract_stated_postings", 0)
        caps = base + [c for c in [_coverage_cap(stated, relevant, "stated contract fields")] if c]
        tags["contract"] = _tag(stated, caps, "Postings stating a contract field")

    if salary and salary.get("status") == "available":
        eligible = salary["counts"]["eligible"]
        caps = base + [(1, "limit: salary figures assume Adzuna amounts are annual and in local currency, which is unverified.")]
        cov = _coverage_cap(eligible, relevant, "usable non-predicted salary ranges")
        tags["salary"] = _tag(eligible, caps + ([cov] if cov else []), "Postings with a usable salary range")

    if skills and skills.get("status") == "available":
        analysable = skills["analysable_postings"]
        caps = base + [(1, "limit: skills come from description snippets, so counts are lower bounds.")]
        cov = _coverage_cap(analysable, relevant, "readable descriptions")
        if cov:
            caps.append(cov)
        catalogue = skills.get("catalogue_coverage_pct")
        if catalogue is not None and catalogue / 100 < COVERAGE_MEDIUM:
            low = catalogue / 100 < COVERAGE_LOW
            caps.append((0 if low else 1,
                         f"limit: only {catalogue}% of analysable postings mention any catalogue skill "
                         f"(under {int((COVERAGE_LOW if low else COVERAGE_MEDIUM) * 100)}%), so the catalogue may fit this role poorly."))
        tags["skills"] = _tag(analysable, caps, "Postings with a readable description")
        for stat in skills.get("technical", []) + skills.get("soft", []):
            tags[f"skill:{stat['id']}"] = _tag(stat["count"], caps, f"Postings mentioning {stat['name']}")

    return {key: tag.model_dump() for key, tag in tags.items()}


# ----------------------------------------------------------------------------- presentation helpers
_LABELS = (("volume", "Posting volume"), ("recency", "Recency"), ("employers", "Employers"),
           ("contract", "Contract fields"), ("salary", "Salary"), ("skills", "Skills overall"))


def summary_line(tags: dict[str, Any]) -> str:
    top = [f"{label} {tags[key]['level']}" for key, label in _LABELS if key in tags]
    return f"Confidence tags assigned ({len(tags)} in total): " + (", ".join(top) if top else "none available") + "."


def markdown_section(tags: dict[str, Any]) -> list[str]:
    lines = [
        "## Confidence",
        "- Confidence reflects how much evidence stands behind each insight (sample size and evidence quality); "
        "it is not a statistical probability. The level is the lowest of the size level and every limit that applies.",
    ]
    for key, label in _LABELS:
        if key in tags:
            tag = tags[key]
            lines.append(f"- {label}: **{tag['level']}** (n={tag['n']}).")
            lines += [f"  - {reason}" for reason in tag["reasons"][1:]]
    skill_tags = [k for k in tags if k.startswith("skill:")]
    if skill_tags:
        lines.append(f"- {len(skill_tags)} individual skill tag(s) are shown inline in the skills section.")
    for key, label in _LABELS:
        if key not in tags:
            lines.append(f"- {label}: no tag, because there is nothing to rate." if key in ("salary", "skills") else "")
    return [line for line in lines if line]
