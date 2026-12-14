"""Typed results of the Day 4 analyses (skills, demand, confidence).

Kept in their own module on purpose: scout/schemas.py (and so the salary models) is not touched by Day 4.
Every field is computed by code from postings; nothing here is written by an LLM.
"""
from typing import Literal

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------------- skills
class SkillStat(BaseModel):
    id: str
    name: str
    kind: Literal["technical", "soft"]
    count: int = Field(description="Postings whose title or description text mentions the skill (lower bound).")
    pct: float = Field(description="count / analysable postings * 100, one decimal (lower bound).")
    supporting_ids: list[str] = Field(description="Ids of the postings that mention the skill, for traceability.")
    matched_forms: dict[str, int] = Field(
        default_factory=dict,
        description="Spellings found in the text and in how many postings, e.g. {'SQL': 12, 'sql': 3}.",
    )


class DescriptionEvidence(BaseModel):
    described_postings: int = Field(description="Postings with a non-empty description.")
    min_length: int | None = None
    max_length: int | None = None
    most_common_length: int | None = None
    most_common_count: int = 0
    truncation_suspected: bool = False
    note: str = ""


class SkillAnalysis(BaseModel):
    status: Literal["available", "no_matches", "no_text", "no_postings"]
    reason: str
    lower_bound: bool = True
    basis: str
    relevant_postings: int
    analysable_postings: int = Field(description="Relevant postings whose description has enough text to read.")
    no_text_postings: int
    min_description_chars: int
    min_support: int
    batch_size: int
    technical: list[SkillStat] = Field(default_factory=list)
    soft: list[SkillStat] = Field(default_factory=list)
    technical_found: int = Field(0, description="Distinct technical skills matched at all, listed or not.")
    soft_found: int = 0
    postings_with_any_skill: int = 0
    catalogue_coverage_pct: float | None = Field(
        None, description="Share of analysable postings that mention at least one catalogue skill.")
    evidence: DescriptionEvidence
    catalogue_version: str
    catalogue_size: int
    notes: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------- demand
class EmployerStat(BaseModel):
    name: str = Field(description="Display name: the most common original spelling.")
    key: str = Field(description="Normalised grouping key.")
    count: int
    share_pct: float = Field(description="count / postings with a named employer * 100.")
    variants: dict[str, int] = Field(description="Every original spelling seen and how often.")


class VolumeWindow(BaseModel):
    days: int
    count: int
    lower_bound: bool = Field(description="True when the fetched sample is smaller than what Adzuna reports.")


class WeekCount(BaseModel):
    week_start: str = Field(description="Monday of the week, YYYY-MM-DD.")
    count: int


class DemandAnalysis(BaseModel):
    status: Literal["available", "no_postings"]
    as_of: str
    relevant_postings: int
    fetched_postings: int = Field(0, description="Postings fetched in this run, before the relevance filter.")
    total_available: int | None = None
    sample_truncated: bool = False
    countries: dict[str, int] = Field(default_factory=dict)
    # employers
    employers: list[EmployerStat] = Field(default_factory=list)
    employers_named_postings: int = 0
    employers_unlisted_postings: int = 0
    distinct_employers: int = 0
    top3_share_pct: float | None = None
    # recency
    parsed_dates: int = 0
    unparseable_dates: int = 0
    future_dated: int = 0
    newest: str | None = None
    oldest: str | None = None
    typical_age_days: float | None = None
    windows: list[VolumeWindow] = Field(default_factory=list)
    weekly: list[WeekCount] = Field(default_factory=list)
    # contract fields as Adzuna states them (nothing inferred)
    contract_time: dict[str, int] = Field(default_factory=dict)
    contract_type: dict[str, int] = Field(default_factory=dict)
    contract_stated_postings: int = 0
    working_arrangement: str = "Not provided by Adzuna's fields; not inferred."
    notes: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------- confidence
class ConfidenceTag(BaseModel):
    level: Literal["Low", "Medium", "High"]
    n: int = Field(description="Number of supporting postings the level is based on.")
    reasons: list[str] = Field(default_factory=list)
