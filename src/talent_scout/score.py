"""Heuristics that turn an Analysis into confidence tags and an outlook."""

from __future__ import annotations

from talent_scout.config import HIGH_MIN, MEDIUM_MIN
from talent_scout.schemas import Analysis, Confidence, Outlook


def confidence_for(supporting: int) -> Confidence:
    """Map the number of supporting postings to a confidence tag."""
    if supporting >= HIGH_MIN:
        return Confidence.HIGH
    if supporting >= MEDIUM_MIN:
        return Confidence.MEDIUM
    return Confidence.LOW


def derive_outlook(analysis: Analysis) -> tuple[Outlook, str]:
    """Rule-based hiring outlook plus a one-line reason citing the numbers."""
    count = analysis.demand.posting_count
    disclose = analysis.compensation.disclose_share
    has_pay = analysis.compensation.median is not None

    if count < 15 or (disclose < 0.3 and not has_pay):
        return (
            Outlook.HARD_TO_FILL,
            f"Only {count} postings and pay data is thin (disclosed in "
            f"{disclose:.0%}) - scarce talent or weak signal.",
        )
    if count >= 60 and disclose >= 0.5:
        return (
            Outlook.FAVOURABLE,
            f"{count} postings with pay disclosed in {disclose:.0%} - plenty "
            "of talent relative to demand.",
        )
    return (
        Outlook.COMPETITIVE,
        f"{count} postings and {disclose:.0%} disclosing pay - many employers "
        "chasing the same profile.",
    )
