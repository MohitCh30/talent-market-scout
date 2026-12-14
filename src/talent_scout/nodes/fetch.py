"""Fetch postings with the model deciding tool calls, then dedupe."""

from __future__ import annotations

import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from talent_scout.schemas import JobPosting
from talent_scout.state import GraphState
from talent_scout.tools.adzuna import map_adzuna_result

logger = logging.getLogger(__name__)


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
        try:
            ai = bound.invoke(messages)
        except Exception as exc:  # a model error must not crash the graph
            logger.warning("Model call failed in fetch (%s); using plan fallback", type(exc).__name__)
            break
        messages.append(ai)
        calls = getattr(ai, "tool_calls", None) or []
        if not calls:
            break
        for call in calls:
            tool = tool_map.get(call.get("name"))
            call_id = call.get("id", "")
            if tool is None:
                # Keep the history valid: every tool_call id needs a tool reply.
                messages.append(
                    ToolMessage(
                        content=json.dumps({"error": f"unknown tool {call.get('name')}"}),
                        tool_call_id=call_id,
                    )
                )
                continue
            args = dict(call.get("args", {}))
            args["country"] = plan.country  # always the resolved country
            try:
                result = tool.invoke(args)
            except Exception as exc:
                logger.warning("Tool call failed (%s)", type(exc).__name__)
                result = []
            # Send a trimmed view to the model; keep the raw postings for mapping.
            messages.append(
                ToolMessage(
                    content=json.dumps(
                        [{**r, "description": (r.get("description") or "")[:200]} for r in result],
                        default=str,
                    ),
                    tool_call_id=call_id,
                )
            )
            raws.extend(result)
        # The graph owns search broadening; another model round-trip here only
        # asks the model to narrate completion after it has already used the tool.
        break

    # If the model never used the tool, fall back to the plan so the run can
    # still gather evidence. This also keeps the broaden loop meaningful.
    if not raws:
        try:
            raws = jobs_tool.invoke(
                {
                    "what": plan.titles[0],
                    "where": plan.location,
                    "max_days_old": plan.max_days_old,
                    "country": plan.country,
                    "page": retries + 1,
                }
            )
        except Exception as exc:
            logger.warning("Fallback tool call failed (%s)", type(exc).__name__)
            raws = []

    postings: list[JobPosting] = []
    for r in raws:
        try:
            postings.append(JobPosting.model_validate(map_adzuna_result(r, plan.country)))
        except Exception as exc:  # one messy record must not sink the run
            logger.warning("Skipping unmappable posting (%s)", type(exc).__name__)
    return {"postings": postings}
