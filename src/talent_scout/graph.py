"""Build the LangGraph StateGraph."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from talent_scout.nodes.analyze import analyze_batch_node, fan_out, merge_node
from talent_scout.nodes.brief import brief_node
from talent_scout.nodes.broaden import broaden_node
from talent_scout.nodes.clarify import clarify_node, needs_clarification
from talent_scout.nodes.fetch import fetch_node
from talent_scout.nodes.intake import intake_node
from talent_scout.nodes.memory import memory_read_node, memory_write_node
from talent_scout.nodes.plan import plan_gate_node, plan_node
from talent_scout.nodes.sufficiency import sufficiency
from talent_scout.state import GraphState


def _analyze_start(state: GraphState) -> dict:
    return {}


def build_graph(llm, jobs_tool, checkpointer=None, store=None, user_id: str = "default"):
    """Wire and compile the graph.

    llm and jobs_tool are injected so the graph can be tested with fakes.
    store (a LangGraph Store) remembers user preferences across runs.
    """
    builder = StateGraph(GraphState)

    builder.add_node("intake", intake_node)
    builder.add_node("memory_read", partial(memory_read_node, store=store, user_id=user_id))
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("plan_gate", plan_gate_node)
    builder.add_node("fetch", partial(fetch_node, llm=llm, jobs_tool=jobs_tool))
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyze_start", _analyze_start)
    builder.add_node("analyze_batch", partial(analyze_batch_node, llm=llm))
    builder.add_node("merge", merge_node)
    builder.add_node("brief", partial(brief_node, llm=llm))
    builder.add_node("memory_write", partial(memory_write_node, store=store, user_id=user_id))

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "memory_read")
    builder.add_conditional_edges(
        "memory_read", needs_clarification, {"clarify": "clarify", "skip": "plan"}
    )
    builder.add_edge("clarify", "plan")
    builder.add_edge("plan", "plan_gate")
    builder.add_edge("plan_gate", "fetch")
    builder.add_conditional_edges(
        "fetch", sufficiency, {"broaden": "broaden", "analyze": "analyze_start"}
    )
    builder.add_edge("broaden", "fetch")
    builder.add_conditional_edges("analyze_start", fan_out, ["analyze_batch"])
    builder.add_edge("analyze_batch", "merge")
    builder.add_edge("merge", "brief")
    builder.add_edge("brief", "memory_write")
    builder.add_edge("memory_write", END)

    kwargs = {"checkpointer": checkpointer}
    if store is not None:
        kwargs["store"] = store
    return builder.compile(**kwargs)
