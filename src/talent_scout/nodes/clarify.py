"""The human-in-the-loop clarifying pause.

Question generation is rule-based on purpose: `interrupt()` re-runs this node
on resume, so anything before it must be deterministic. Calling an LLM to
phrase questions would risk different questions on replay and break the
mapping from answers back to fields.
"""

from __future__ import annotations

from typing import Literal

from langgraph.types import interrupt

from talent_scout.geo import infer_country
from talent_scout.schemas import ClarifyingQuestion, HiringRequest
from talent_scout.state import GraphState

GENERIC_ROLES = {"engineer", "developer", "analyst", "manager", "designer", "consultant"}
LEVEL_WORDS = {"senior", "junior", "lead", "sr", "jr", "staff", "principal"}
VAGUE = {"", "idk", "unknown", "any", "n/a", "not sure", "whatever"}
# Region names that alone are too broad to search (need a city).
REGION_ONLY = {
    "texas", "california", "india", "usa", "us", "uk", "england", "canada",
    "australia", "germany", "france", "netherlands", "spain", "italy",
    "united states", "united kingdom",
}


def _role_is_generic(role: str) -> bool:
    tokens = [t for t in role.lower().replace(",", " ").split() if t]
    if not tokens:
        return True
    return all(t in GENERIC_ROLES or t in LEVEL_WORDS for t in tokens)


def _questions_for(req: HiringRequest, answers: dict) -> list[ClarifyingQuestion]:
    qs: list[ClarifyingQuestion] = []
    if not answers.get("country") and infer_country(req.location) is None:
        qs.append(ClarifyingQuestion(question="Which country is this role in?", field="country"))
    if _role_is_generic(req.role) and not req.seniority:
        qs.append(
            ClarifyingQuestion(
                question=f"What kind of {req.role}? (e.g. software, data, civil, mechanical)",
                field="role",
            )
        )
    if req.location.strip().lower() in REGION_ONLY:
        qs.append(ClarifyingQuestion(question=f"Which city in {req.location}?", field="location"))
    return qs[:3]


def needs_clarification(state: GraphState) -> Literal["clarify", "skip"]:
    req = state["request"]
    answers = state.get("answers", {})
    if answers.get("country") or answers.get("role") or answers.get("location"):
        return "skip"
    return "clarify" if _questions_for(req, answers) else "skip"


def _is_vague(value: str | None) -> bool:
    return (value or "").strip().lower() in VAGUE


def clarify_node(state: GraphState) -> dict:
    req = state["request"]
    answers = state.get("answers", {})
    questions = _questions_for(req, answers)

    payload = {"questions": [q.model_dump() for q in questions]}
    answer = interrupt(payload)
    answer = answer if isinstance(answer, dict) else {}

    # One re-ask for vague answers, then proceed with an assumption.
    vague = [q.field for q in questions if _is_vague(answer.get(q.field))]
    reask_questions = [
        ClarifyingQuestion(question=f"Please be specific for {f}.", field=f) for f in vague
    ]
    assumptions: list[str] = []
    if reask_questions:
        reask = interrupt({"questions": [q.model_dump() for q in reask_questions]})
        reask = reask if isinstance(reask, dict) else {}
        answer = {**answer, **{k: v for k, v in reask.items() if not _is_vague(v)}}
    for f in vague:
        if _is_vague(answer.get(f)):
            assumptions.append(f"No specific {f} given; proceeding with a default.")

    updates = {k: v for k, v in answer.items() if k in HiringRequest.model_fields and not _is_vague(v)}
    new_req = req.model_copy(update=updates)
    # Keep both rounds of questions in the record (dedupe by text).
    asked = list({q.question: q for q in questions + reask_questions}.values())
    return {
        "request": new_req,
        "answers": {**answers, **answer},
        "questions": asked,
        "assumptions": assumptions,
    }
