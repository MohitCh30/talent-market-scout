"""Decide whether we have enough postings or should broaden the search."""

from __future__ import annotations

from typing import Literal

from talent_scout.config import MAX_RETRIES, MIN_POSTINGS
from talent_scout.state import GraphState


def sufficiency(state: GraphState) -> Literal["broaden", "analyze"]:
    if len(state.get("postings", [])) >= MIN_POSTINGS:
        return "analyze"
    if state.get("retries", 0) >= MAX_RETRIES:
        return "analyze"
    return "broaden"
