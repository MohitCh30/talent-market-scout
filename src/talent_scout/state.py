"""The typed graph state and its reducers."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from talent_scout.schemas import (
    Analysis,
    ClarifyingQuestion,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


def merge_dict(old: dict | None, new: dict | None) -> dict:
    """Merge two dicts, newer keys winning.

    Used for batch analyses keyed by batch index so that re-entering the
    analysis (after a retry or a resume) overwrites instead of appending
    duplicates.
    """
    return {**(old or {}), **(new or {})}


class GraphState(TypedDict, total=False):
    request: HiringRequest
    questions: list[ClarifyingQuestion]
    answers: dict[str, str]
    search_plan: SearchPlan
    postings: list[JobPosting]
    raw_counts: int
    retries: int
    analysis: Analysis
    batch_analyses: Annotated[dict[str, Analysis], merge_dict]
    brief: MarketBrief
    assumptions: Annotated[list[str], operator.add]
    error: str | None
