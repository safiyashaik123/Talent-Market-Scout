"""The typed graph state: the single object every node reads from and writes to.

Each node returns only the keys it changes. LangGraph merges them into the state.
Fields annotated with operator.add are APPENDED to instead of replaced (a "reducer").
"""
import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- Input (Step 1) ---
    role: str
    location: str
    details: str  # optional free text: seniority, remote/on-site, currency...

    # --- Clarification (Step 2) ---
    is_clear: bool
    clarifying_questions: list[str]
    clarification_answers: list[dict[str, Any]]  # [{round, questions, answer}]
    clarification_rounds: int
    resolved_role: str  # role after the LLM merged the user's answers
    resolved_location: str

    # --- Plan + retrieval (Step 3) ---
    search_plan: dict[str, Any]
    postings: list[dict[str, Any]]  # ALL deduplicated postings, never modified or dropped
    relevant_postings: list[dict[str, Any]]  # subset of `postings` judged relevant (same dicts, untouched)
    exclusions: list[dict[str, Any]]  # one record per excluded posting: id, title, company, reason, source
    relevance_verdicts: dict[str, dict[str, Any]]  # borderline title -> model verdict, reused across retry rounds
    salary_analysis: dict[str, Any]  # SalaryAnalysis.model_dump(): deterministic, computed from relevant_postings
    relevance_stats: dict[str, Any]  # counts from the relevance filter (fetched, relevant, kept_unverified, ...)
    skill_analysis: dict[str, Any]  # SkillAnalysis.model_dump(): deterministic lower-bound counts
    demand_analysis: dict[str, Any]  # DemandAnalysis.model_dump(): employers, recency, contract fields
    confidence_tags: dict[str, dict[str, Any]]  # tag key -> ConfidenceTag.model_dump()
    total_available: int  # how many matches Adzuna says exist (largest seen)
    retry_count: int  # how many times we have broadened the search
    fetch_errors: Annotated[list[str], operator.add]

    # --- Control / output ---
    fatal_error: str  # set when the run cannot continue honestly
    report_markdown: str  # the analysis report built by `preview` (unchanged since Day 4)
    aggregate_only: bool  # input flag: write the brief without any listing-level detail (for public samples)
    brief: dict[str, Any]  # Day 5: MarketBrief.model_dump(): the structured brief
    brief_markdown: str  # Day 5: the same brief as readable Markdown
    brief_error: str  # set only if building the brief failed; the analysis report is still available
    run_notes: Annotated[list[str], operator.add]  # audit trail shown in the brief
