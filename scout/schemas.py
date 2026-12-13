"""Pydantic models: the shapes the LLM must return, and the normalised posting."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClarityCheck(BaseModel):
    """LLM verdict on whether a hiring request is specific enough to search."""

    is_clear: bool = Field(
        description="True only if role and location are specific enough to search real job postings."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1-3 short, targeted questions. Empty when is_clear is true.",
    )
    role: str = Field(description="Best normalised job title, using any answers already given.")
    location: str = Field(
        description="Best normalised location (city, region, country), using any answers already given."
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made when the request is still not fully clear.",
    )


class SearchPlan(BaseModel):
    """What to search for. Produced by the LLM, then validated in code."""

    country_code: str = Field(description="Two-letter lowercase Adzuna country code, e.g. 'in', 'us', 'gb'.")
    title_variants: list[str] = Field(
        description="1-3 job titles employers really use for this role, most common first."
    )
    where: str = Field(
        description="City or region to search, or an empty string for the whole country."
    )
    max_days_old: int = Field(default=30, description="Only postings newer than this many days.")
    target_postings: int = Field(default=100, description="How many postings to aim for in total.")
    rationale: str = Field(default="", description="One sentence explaining the plan.")


class TitleVerdict(BaseModel):
    """The model's relevance verdict for one numbered candidate posting."""

    index: int = Field(description="The number of the candidate posting this verdict is for.")
    relevant: bool = Field(description="True if the posting belongs to the requested role.")
    reason: str = Field(default="", description="At most 12 words explaining the verdict.")


class TitleVerdicts(BaseModel):
    """One verdict per numbered candidate posting."""

    verdicts: list[TitleVerdict] = Field(default_factory=list)


class JobPosting(BaseModel):
    """One normalised job posting. Salary fields are RAW here; Day 2 normalises them."""

    id: str
    title: str
    company: str = ""
    location: str = ""
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False  # True = Adzuna's estimate, NOT pay the employer disclosed
    contract_type: str = ""
    contract_time: str = ""
    category: str = ""
    created: str = ""
    url: str = ""
    source_query: str = ""
    # Country code of the Adzuna request that returned this posting (set from the request itself,
    # never guessed from the job's location text). Empty = unknown.
    source_country: str = ""


# ----------------------------------------------------------------------------- salary analysis
class SalaryCounts(BaseModel):
    """Every relevant posting lands in exactly one bucket, so these add up to `relevant_postings`."""

    relevant_postings: int = 0
    eligible: int = 0  # non-predicted, complete, valid range: the ONLY postings used in the statistics
    predicted: int = 0  # Adzuna-predicted salary (reported separately, never in the statistics)
    no_salary: int = 0  # neither salary_min nor salary_max present
    incomplete: int = 0  # non-predicted, only one end of the range present
    invalid: int = 0  # non-predicted, an end is non-numeric, not finite or not positive
    reversed: int = 0  # non-predicted, salary_min greater than salary_max
    unknown_predicted_flag: int = 0  # has a salary but salary_is_predicted is missing/unreadable
    other_country: int = 0  # requested from a different country than the one analysed
    country_unknown: int = 0  # no source_country recorded
    other_country_breakdown: dict[str, int] = Field(default_factory=dict)


class SalaryStats(BaseModel):
    """Statistics over the midpoint (min+max)/2 of each ELIGIBLE posting. Never includes predicted values."""

    n: int
    median: float
    p25: float
    p75: float
    observed_min: float  # lowest raw salary_min among eligible postings
    observed_max: float  # highest raw salary_max among eligible postings
    method: str


class PredictedSalarySummary(BaseModel):
    """Adzuna-PREDICTED salaries. Counts and observed raw range only: no median, no percentiles."""

    label: str = (
        "Adzuna-predicted estimates. They are not advertised pay and are excluded from the statistics."
    )
    count: int = 0
    valid_range_count: int = 0
    observed_min: Optional[float] = None
    observed_max: Optional[float] = None


class SalaryAnalysis(BaseModel):
    """Deterministic salary analysis of the relevant postings of ONE country. No LLM is involved."""

    status: Literal["available", "insufficient_sample", "no_salary_data", "currency_unknown"]
    reason: str
    country: str
    currency: Optional[str] = None  # ISO 4217 code, or None when no documented currency is known
    currency_source: str = ""
    period: str = "annual"
    units_assumption: str = ""
    units_inspected: bool = False  # True only for countries whose listings were manually inspected
    min_records: int = 5
    counts: SalaryCounts = Field(default_factory=SalaryCounts)
    coverage_pct: Optional[float] = None  # eligible / relevant postings * 100
    stats: Optional[SalaryStats] = None
    predicted: PredictedSalarySummary = Field(default_factory=PredictedSalarySummary)
    ids_by_bucket: dict[str, list[str]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
