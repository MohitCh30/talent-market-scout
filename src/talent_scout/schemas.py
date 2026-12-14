"""All Pydantic models shared across the agent.

These are the typed contracts: graph state carries them, the LLM is asked to
produce them through structured output, and the final brief is one of them.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class HiringRequest(_Model):
    """What the user asked for, normalized."""

    role: str
    location: str
    seniority: str | None = None
    remote: bool | None = None
    currency: str | None = None
    details: str | None = None


class ClarifyingQuestion(_Model):
    """One targeted question shown to the user during the pause."""

    question: str
    field: str
    options: list[str] | None = None


class SearchPlan(_Model):
    """The concrete query the agent will send to the jobs API."""

    titles: list[str]
    location: str
    country: str
    max_days_old: int = 30


class JobPosting(_Model):
    """One normalized job posting."""

    id: str
    title: str
    company: str
    location: str
    description: str
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = ""
    salary_period: Literal["year", "hour", "month", "unknown"] = "unknown"
    created: str | None = None
    url: str = ""


class SkillCount(_Model):
    """A skill and how many postings asked for it, with merged variants."""

    skill: str
    count: int
    variants: list[str] = Field(default_factory=list)


class CompensationSummary(_Model):
    """Pay statistics in one currency and period."""

    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    currency: str = ""
    period: str = "year"
    disclose_share: float = 0.0
    sample_size: int = 0
    excluded_currencies: dict[str, int] = Field(default_factory=dict)


class DemandSummary(_Model):
    """How many postings and who is hiring."""

    posting_count: int = 0
    recent_share: float = 0.0
    top_employers: list[tuple[str, int]] = Field(default_factory=list)


class Analysis(_Model):
    """The market analysis across the three dimensions."""

    demand: DemandSummary = Field(default_factory=DemandSummary)
    compensation: CompensationSummary = Field(default_factory=CompensationSummary)
    skills: list[SkillCount] = Field(default_factory=list)


class BatchAnalysis(_Model):
    """What one analysis batch returns; pay is recomputed from the postings."""

    demand: DemandSummary = Field(default_factory=DemandSummary)
    skills: list[SkillCount] = Field(default_factory=list)


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Outlook(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class Insight(_Model):
    """One finding, tagged with confidence and how many postings back it."""

    text: str
    confidence: Confidence = Confidence.LOW
    supporting_postings: int = 0


class RunNotes(_Model):
    """What happened during the run, for transparency."""

    questions_asked: list[str] = Field(default_factory=list)
    answers: list[str] = Field(default_factory=list)
    postings_analysed: int = 0
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(_Model):
    """The final deliverable: a short, structured brief for a CSM/client."""

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommended_title: str = ""
    salary_band_low: float | None = None
    salary_band_high: float | None = None
    top_skills: list[str] = Field(default_factory=list)
    outlook: Outlook = Outlook.COMPETITIVE
    outlook_reason: str = ""
    run_notes: RunNotes = Field(default_factory=RunNotes)
