"""Widen the search so a retry actually returns different postings."""

from __future__ import annotations

from talent_scout.state import GraphState


def broaden_node(state: GraphState) -> dict:
    plan = state["search_plan"]
    titles = list(dict.fromkeys(plan.titles + [f"{t} jobs" for t in plan.titles] + ["senior " + plan.titles[0]]))
    new_plan = plan.model_copy(
        update={"titles": titles, "max_days_old": min(plan.max_days_old * 2, 90)}
    )
    return {"search_plan": new_plan, "retries": state.get("retries", 0) + 1}
