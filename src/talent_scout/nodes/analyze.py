"""Parallel batch analysis with Send, then merge."""

from __future__ import annotations

import logging

from langgraph.types import Send

from talent_scout.config import BATCH_SIZE
from talent_scout.llm import structured
from talent_scout.normalize import canonicalize_skills, summarize_compensation
from talent_scout.schemas import Analysis, DemandSummary, SkillCount
from talent_scout.state import GraphState

logger = logging.getLogger(__name__)


def fan_out(state: GraphState) -> list[Send]:
    postings = state.get("postings", [])
    chunks = [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)] or [[]]
    return [
        Send("analyze_batch", {"batch_index": i, "batch": chunk})
        for i, chunk in enumerate(chunks)
    ]


def analyze_batch_node(state: dict, llm) -> dict:
    batch = state.get("batch", [])
    index = str(state.get("batch_index", 0))
    if not batch:
        return {"batch_analyses": {index: Analysis()}}
    lines = [
        f"- {p.title} at {p.company} ({p.location}); pay "
        f"{p.salary_min}-{p.salary_max} {p.salary_currency}/{p.salary_period}. "
        f"{p.description[:400]}"
        for p in batch
    ]
    prompt = (
        "Analyse these job postings. Count the top skills once per posting, "
        "summarize pay and demand. Postings:\n" + "\n".join(lines)
    )
    try:
        analysis = structured(llm, Analysis).invoke(prompt)
    except Exception as exc:
        logger.warning("Batch %s analysis failed (%s)", index, type(exc).__name__)
        return {
            "batch_analyses": {index: Analysis()},
            "assumptions": [f"Batch {index} analysis failed; evidence is incomplete."],
        }
    return {"batch_analyses": {index: analysis}}


def _merge_employers(batches: list[Analysis]) -> list[tuple[str, int]]:
    totals: dict[str, int] = {}
    for b in batches:
        for name, count in b.demand.top_employers:
            totals[name] = totals.get(name, 0) + count
    return sorted(totals.items(), key=lambda kv: -kv[1])


def _merge_skills(batches: list[Analysis]) -> list[SkillCount]:
    raw: dict[str, int] = {}
    for b in batches:
        for s in b.skills:
            raw[s.skill] = raw.get(s.skill, 0) + s.count
    return canonicalize_skills(raw)


def merge_node(state: GraphState) -> dict:
    all_batches = state.get("batch_analyses", {})
    postings = state.get("postings", [])
    # Only read the batches for the current posting set, so stale keys from an
    # earlier fan-out (after a resume or a changed set) cannot inflate counts.
    n_batches = max(1, -(-len(postings) // BATCH_SIZE))
    batches = [all_batches[str(i)] for i in range(n_batches) if str(i) in all_batches]

    weighted = sum(b.demand.recent_share * b.demand.posting_count for b in batches)
    total = sum(b.demand.posting_count for b in batches)
    merged = Analysis(
        demand=DemandSummary(
            posting_count=len(postings),
            recent_share=(weighted / total) if total else 0.0,
            top_employers=_merge_employers(batches)[:10],
        ),
        compensation=summarize_compensation(postings),
        skills=_merge_skills(batches),
    )
    return {"analysis": merged}
