"""Intake: normalize the hiring request."""

from __future__ import annotations

from talent_scout.schemas import HiringRequest
from talent_scout.state import GraphState


def intake_node(state: GraphState) -> dict:
    req = state["request"]
    if isinstance(req, dict):
        req = HiringRequest.model_validate(req)
    req = req.model_copy(update={"role": req.role.strip(), "location": req.location.strip()})
    return {"request": req}
