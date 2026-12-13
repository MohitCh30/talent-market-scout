"""Fetch postings with the model deciding tool calls, then dedupe."""

from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from talent_scout.normalize import dedupe_postings
from talent_scout.schemas import JobPosting
from talent_scout.state import GraphState
from talent_scout.tools.adzuna import map_adzuna_result


def fetch_node(state: GraphState, llm, jobs_tool) -> dict:
    plan = state["search_plan"]
    retries = state.get("retries", 0)
    tool_map = {jobs_tool.name: jobs_tool}
    bound = llm.bind_tools([jobs_tool]) if hasattr(llm, "bind_tools") else llm

    messages = [
        SystemMessage(
            content="You gather job postings. Call search_jobs with the given titles and "
            "location. Do not make up postings."
        ),
        HumanMessage(
            content=(
                f"Titles: {plan.titles}\nLocation: {plan.location}\n"
                f"Max age (days): {plan.max_days_old}\nPage: {retries + 1}"
            )
        ),
    ]
    raws: list[dict] = []
    for _ in range(5):
        ai = bound.invoke(messages)
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        for call in calls:
            tool = tool_map.get(call.get("name"))
            if tool is None:
                continue
            try:
                result = tool.invoke(call.get("args", {}))
            except Exception:
                result = []
            messages.append(
                ToolMessage(content=json.dumps(result, default=str), tool_call_id=call.get("id", ""))
            )
            raws.extend(result)

    # If the model never used the tool, fall back to the plan so the run can
    # still gather evidence. This also keeps the broaden loop meaningful.
    if not raws:
        raws = jobs_tool.invoke(
            {
                "what": plan.titles[0],
                "where": plan.location,
                "max_days_old": plan.max_days_old,
                "page": retries + 1,
            }
        )

    postings = [JobPosting.model_validate(map_adzuna_result(r, plan.country)) for r in raws]
    return {"postings": dedupe_postings(postings), "raw_counts": len(raws)}
