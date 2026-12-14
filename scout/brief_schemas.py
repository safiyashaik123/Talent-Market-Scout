"""Typed market brief (Day 5). Every field is filled by code from the Day 2-4 analyses; no LLM writes any of it.

The brief is built through these Pydantic models and then rendered to JSON and Markdown, so neither output is
parsed from free text.
"""
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1"
Level = Literal["Low", "Medium", "High"]


class BriefRequest(BaseModel):
    role: str = ""
    location: str = ""
    details: str = ""
    resolved_role: str = ""
    resolved_location: str = ""
    country: str = ""
    title_variants: list[str] = Field(default_factory=list)
    max_days_old: Optional[int] = None


class Insight(BaseModel):
    id: str
    text: str
    n: int = Field(description="Number of postings the insight rests on.")
    confidence: Optional[Level] = Field(None, description="None when the insight has no confidence tag.")
    confidence_key: Optional[str] = None


class TitleCandidate(BaseModel):
    title: str
    count: int


class SalaryBand(BaseModel):
    status: str
    currency: Optional[str] = None
    period: str = "annual (assumed)"
    low: Optional[float] = Field(None, description="25th percentile of advertised, non-predicted midpoints.")
    median: Optional[float] = None
    high: Optional[float] = Field(None, description="75th percentile of advertised, non-predicted midpoints.")
    n: int = 0
    coverage_pct: Optional[float] = Field(None, description="Share of relevant postings with a usable advertised range.")
    confidence: Optional[Level] = None
    note: str = ""


class SkillRef(BaseModel):
    name: str
    kind: Literal["technical", "soft"]
    count: int
    pct: float
    confidence: Optional[Level] = None


class Recommendations(BaseModel):
    suggested_title: str
    title_candidates: list[TitleCandidate] = Field(default_factory=list)
    title_note: str = ""
    salary_band: SalaryBand
    top_skills: list[SkillRef] = Field(default_factory=list)
    skills_note: str = ""


class OutlookSignal(BaseModel):
    name: str
    high: bool
    value: Optional[float] = None
    threshold: str
    detail: str


class HiringOutlook(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One line.")
    high_signals: int
    signals: list[OutlookSignal]
    confidence: Level
    basis: str


class ClarificationRound(BaseModel):
    round: int
    questions: list[str]
    answer: str


class SearchSummary(BaseModel):
    fetched: int = 0
    relevant: int = 0
    excluded_by_rules: int = 0
    excluded_after_model_review: int = 0
    kept_unverified: int = 0
    broaden_rounds: int = 0
    adzuna_reported_matches: Optional[int] = None
    country: str = ""
    where: str = ""
    max_days_old: Optional[int] = None


class RunNotes(BaseModel):
    questions_asked: list[ClarificationRound] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    search: SearchSummary = Field(default_factory=SearchSummary)
    notes: list[str] = Field(default_factory=list)


class DataQuality(BaseModel):
    partial_fetch_failure: bool = False
    fetch_errors: list[str] = Field(default_factory=list)
    sample_truncated: bool = False
    unverified_relevance_share_pct: Optional[float] = None
    description_note: str = ""
    warnings: list[str] = Field(default_factory=list)


class EvidencePosting(BaseModel):
    id: str
    title: str = ""
    company: str = ""
    location: str = ""
    category: str = ""
    created: str = ""
    url: str = ""


class MarketBrief(BaseModel):
    schema_version: str = SCHEMA_VERSION
    status: Literal["ok", "failed"]
    detail_level: Literal["local_full", "aggregate_only"]
    generated_at: str = Field(description="UTC time the brief was generated (ISO 8601).")
    request: BriefRequest
    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Optional[Recommendations] = None
    hiring_outlook: Optional[HiringOutlook] = None
    run_notes: RunNotes = Field(default_factory=RunNotes)
    data_quality: DataQuality = Field(default_factory=DataQuality)
    failure_reason: str = ""
    analyses: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    attribution: str
    detail_note: str
    evidence: Optional[list[EvidencePosting]] = Field(
        None, description="Per-posting references. Present only in local_full briefs."
    )
