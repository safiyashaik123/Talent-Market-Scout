"""Pydantic models: the shapes the LLM must return, and the normalised posting."""
from typing import Optional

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
