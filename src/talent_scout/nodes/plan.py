"""Plan the search, with an optional approval pause."""

from __future__ import annotations

from langgraph.types import interrupt

from talent_scout.config import get_settings
from talent_scout.geo import ADZUNA_COUNTRIES, infer_country
from talent_scout.schemas import SearchPlan
from talent_scout.state import GraphState


def _resolve_country(raw: str | None, location: str, default: str) -> str:
    """Turn a free-text country answer into an Adzuna code, safely."""
    if raw:
        text = raw.strip()
        code = infer_country(text) or (text.lower() if text.lower() in ADZUNA_COUNTRIES else None)
        if code:
            return code
    return infer_country(location) or default


def plan_node(state: GraphState) -> dict:
    req = state["request"]
    titles = [req.role]
    if req.seniority:
        titles.insert(0, f"{req.seniority} {req.role}")
    answers = state.get("answers", {})
    country = _resolve_country(answers.get("country"), req.location, get_settings().adzuna_country)
    plan = SearchPlan(
        titles=titles,
        location=req.location,
        country=country,
        max_days_old=30,
    )
    return {"search_plan": plan}


def plan_gate_node(state: GraphState) -> dict:
    """Optional second pause: let the user approve or edit the plan."""
    if not get_settings().require_plan_approval:
        return {}
    plan = state["search_plan"]
    decision = interrupt({"plan": plan.model_dump(), "action": "approve_or_edit"})
    decision = decision if isinstance(decision, dict) else {}
    if decision.get("approved", True):
        return {}
    try:
        return {"search_plan": SearchPlan.model_validate(decision.get("plan", plan.model_dump()))}
    except Exception:
        return {"assumptions": ["Edited plan was invalid; kept the original plan."]}
