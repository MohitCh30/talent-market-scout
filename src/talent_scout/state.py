"""The typed graph state and its reducers."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from talent_scout.normalize import dedupe_postings
from talent_scout.schemas import (
    Analysis,
    BatchAnalysis,
    ClarifyingQuestion,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
)


def merge_dict(old: dict | None, new: dict | None) -> dict:
    """Merge two dicts, newer keys winning (used for keyed batch analyses)."""
    return {**(old or {}), **(new or {})}


def merge_postings(old: list[JobPosting] | None, new: list[JobPosting] | None) -> list[JobPosting]:
    """Accumulate postings across fetch/broaden retries, deduped.

    Without this, a thinner later page would erase the evidence already found.
    """
    return dedupe_postings((old or []) + (new or []))


class GraphState(TypedDict, total=False):
    request: HiringRequest
    questions: list[ClarifyingQuestion]
    answers: dict[str, str]
    search_plan: SearchPlan
    postings: Annotated[list[JobPosting], merge_postings]
    retries: int
    analysis: Analysis
    batch_analyses: Annotated[dict[str, BatchAnalysis], merge_dict]
    brief: MarketBrief
    assumptions: Annotated[list[str], operator.add]
